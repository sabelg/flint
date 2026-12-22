"""Resolve a walkable alternate camera per bed after all furniture is placed."""
from std.math import abs
from flint.core.math import Vec3
from flint.core.serial import BlobWriter


def _clear(eye:Vec3,bounds:List[Vec3],floor:Float32) -> Bool:
    for j in range(0,len(bounds),2):
        var p=bounds[j]
        if abs(p.y-floor)>0.1:
            continue
        var size=bounds[j+1]
        var x=max(Float32(0),abs(p.x-eye.x)-size.x*0.5)
        var z=max(Float32(0),abs(p.z-eye.z)-size.z*0.5)
        if x*x+z*z<0.225*0.225:
            return False
    return True


def _view(centre:Vec3,heading:Vec3,bounds:List[Vec3]) raises -> Tuple[Vec3,Vec3]:
    var x=centre.x;var y=centre.y;var z=centre.z
    var face=heading.x
    var room=Int(heading.y)
    if heading.z!=0:
        var focal=Vec3(x,y+1.124,z-heading.z*0.634)
        for advance in [2.387,2.181,1.97,1.721]:
            for side in [-0.416,0.0,0.452]:
                var eye=Vec3(x+Float32(side),y+1.469,z+heading.z*Float32(advance))
                if _clear(eye,bounds,y):
                    return (eye,focal)
        raise Error("no clear axial view in suite "+String(room))
    var focus=Vec3(x-face*0.995,y+1.27,z)
    # The den and alcove beds have a solid partition at the foot of the bed.
    if ((room==110 or room==126) and abs(z+22.162)<0.05) or room==131:
        for side in [1.66,1.544,1.385]:
            for advance in [1.065,0.883,0.694]:
                var eye=Vec3(x+face*Float32(advance),y+1.616,z-Float32(side))
                if _clear(eye,bounds,y):
                    return (eye,Vec3(x-face*0.543,y+1.086,z))
    for back in [2.036,1.818,1.606,1.496,1.361]:
        for side in [0.188,-0.188,0.0,0.496,-0.496]:
            var eye=Vec3(x+face*Float32(back),y+1.358,z+Float32(side))
            if not _clear(eye,bounds,y):
                continue
            var free=True
            for j in range(0,len(bounds),2):
                var c=bounds[j]
                var size=bounds[j+1]
                if abs(c.y-y)>0.1 or size.y<1.32:
                    continue
                # Clip the sightline fan against the depth interval of
                # each tall obstacle. A clear centre ray alone can leave
                # half the frame behind an open door or a screen.
                var depth=face*(eye.x-c.x)
                var far=min(Float32(back)+0.901,depth+size.x/2)
                if far<=0 or depth-size.x/2>Float32(back)+0.901:
                    continue
                var u=far/(Float32(back)+0.995)
                var mid=eye.z+(z-eye.z)*u
                if abs(mid-c.z)<size.z*0.5+1.575*u+0.093:
                    free=False
                    break
            if free:
                return (eye,focus)
    for offset in [1.832,-1.832,1.653,-1.653]:
        for advance in [0.756,0.433,1.114]:
            var eye=Vec3(x+face*Float32(advance),y+1.523,z+Float32(offset))
            if _clear(eye,bounds,y):
                return (eye,focus)
    raise Error("no walkable bedroom camera in suite "+String(room))


def bedroom_views(mut b:BlobWriter,beds:List[Vec3],bounds:List[Vec3]) raises:
    if len(beds)!=258:
        raise Error("room inventory mismatch")
    b.u32(UInt32(len(beds)//2))
    for k in range(0,len(beds),2):
        var lens=_view(beds[k],beds[k+1],bounds)
        b.u32(UInt32(beds[k+1].y))
        b.vec3(lens[0])
        b.vec3(lens[1])
    print("Bedroom cameras",len(beds)//2)
