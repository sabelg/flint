"""Seat throws and piped linen bolsters in the room's reusable NativeMesh catalog."""
from std.math import sin, cos, abs, sqrt, exp
from flint.core.math import Vec3
from flint.assets.model import NativeMesh

comptime _PI=Float32(3.14159265)


def _cloth(u:Float32,t:Float32)->Vec3:
    # Traverse the arm from the depression in the seat to the long loose end.
    # The two bends meet the straight panels tangentially. The pile is thickest
    # over the crown and gathers into vertical scallops below the outer turn.
    var bend=min(Float32(1),max(Float32(0),(t-0.21)/0.105))
    var right=min(Float32(1),max(Float32(0),(t-0.51)/0.105))
    var outside=max(Float32(0),(t-0.615)/0.385)
    var inside=max(Float32(0),(0.21-t)/0.21)
    var top=min(Float32(1),max(Float32(0),(t-0.315)/0.195))
    var c1=cos(1.570796*bend);var s1=sin(1.570796*bend)
    var c2=cos(1.570796*right);var s2=sin(1.570796*right)
    var z=-0.165+0.068*(1-c1)+0.194*top+0.068*s2
    var y=0.183+0.069*s1-0.069*(1-c2)-0.382*outside-0.201*inside
    var wave=12.6*u+0.64*sin(4.7*t+3*u)+0.41*sin(5.7*u+t)
    var fold=0.014*sin(wave)+0.008*sin(1.87*wave+0.78*t)+0.002*sin(30*u-7*t)
    var seam=exp(-1500*(abs(u)-0.942)*(abs(u)-0.942))
    var hem=exp(-6400*(t-0.964)*(t-0.964))
    var pile=fold*(0.58+outside)+0.003*seam+0.0035*hem
    var draw=outside*outside
    y+=pile*(s1-s2)+draw*(0.029*sin(3*u+1.21)+0.007*cos(11*u))
    z+=pile*(s2-c1)+draw*(0.014*cos(5*u)+0.012)-inside*0.069
    return Vec3(0.476*u+0.031*sin(4*t+0.47*u)+0.032*draw,y/0.55,z/0.44)


def arm_throw()->NativeMesh:
    var m=NativeMesh()
    for i in range(37):
        var u=Float32(i-18)/18
        for j in range(41):
            var t=Float32(j)/40
            var p=_cloth(u,t)
            var dx=(_cloth(u+0.001,t)-_cloth(u-0.001,t))*500
            var dz=(_cloth(u,t+0.001)-_cloth(u,t-0.001))*500
            var n=dz.cross(dx).normalized()
            m.positions.append(p.x);m.positions.append(p.y);m.positions.append(p.z)
            m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
            if i>0 and j>0:
                var k=i*41+j
                for ix in [k-42,k-1,k,k-42,k,k-41]:
                    m.indices.append(ix)
    return m^


def bolster()->NativeMesh:
    # Closed, indexed surface of revolution. Each end is drawn in under a
    # fabric-covered button, then raised into a corded ring under tension.
    comptime N=32
    var ax:List[Float32]=[0.0,0.16,0.318,0.385,0.406,0.417,0.426,0.44,0.457,0.474,0.489,0.48,0.453,0.445,0.461,0.463]
    var rad:List[Float32]=[0.496,0.492,0.476,0.464,0.443,0.454,0.461,0.458,0.441,0.389,0.279,0.154,0.093,0.068,0.061,0.026]
    var m=NativeMesh()
    var last=len(ax)-1
    for j in range(-last,last+1):
        var k=abs(j)
        var sign=Float32(-1 if j<0 else 1)
        var lo=max(0,k-1);var hi=min(last,k+1)
        var dr=rad[hi]-rad[lo];var dx=ax[hi]-ax[lo]
        for i in range(N):
            var a=2*_PI*Float32(i)/N
            var r=rad[k]*(1+0.017*sin(9*a+ax[k]*6)+0.009*sin(13*a-ax[k]*11))
            var x=sign*(ax[k]+0.006*sin(11*a+ax[k])*ax[k])
            var n=Vec3(0 if j==0 else -sign*dr,cos(a)*dx,sin(a)*dx).normalized()
            m.positions.append(x);m.positions.append(cos(a)*r);m.positions.append(sin(a)*r)
            m.normals.append(n.x);m.normals.append(n.y);m.normals.append(n.z)
            if j>-last:
                var c=(j+last)*N+i;var d=(j+last)*N+(i+1)%N
                for v in [c-N,d-N,d,c-N,d,c]:
                    m.indices.append(v)
    for hand in [-1,1]:
        var base=(2*last*N if hand==1 else 0)
        var pole=m.vertex_count()
        m.positions.append(0.464*Float32(hand));m.positions.append(0);m.positions.append(0)
        m.normals.append(Float32(hand));m.normals.append(0);m.normals.append(0)
        for i in range(N):
            m.indices.append(base+i);m.indices.append(base+(i+hand+N)%N);m.indices.append(pole)
    return m^


def _emit(mut mesh:NativeMesh,p:Vec3,n:Vec3):
    mesh.positions.append(p.x);mesh.positions.append(p.y);mesh.positions.append(p.z)
    mesh.normals.append(n.x);mesh.normals.append(n.y);mesh.normals.append(n.z)


def _quad(mut mesh:NativeMesh,a:Int,b:Int,c:Int,d:Int):
    for v in [a,b,c,a,c,d]:
        mesh.indices.append(v)


def _rim(t:Float32)->Vec3:
    # The perimeter is a squircle traced by a ray from the cushion centre.
    # Uniform angular samples keep the welting and the cushion edge coincident.
    var c=cos(t);var s=sin(t)
    var x=c*c;var z=s*s
    x=x*x;z=z*z
    var radius=0.496/sqrt(sqrt(sqrt(x*x+z*z)))
    return Vec3(radius*c,0,radius*s)


def _pad_point(t:Float32,v:Float32)->Vec3:
    var p=_rim(t)
    var q=abs(v)
    var bend=min(Float32(1),max(Float32(0),(q-0.308)/0.261))
    var across=max(Float32(0),(q-0.569)/0.431)
    var fullness=0.306+0.133*sin(1.570796*bend)
    var r=(1-0.078*(1-cos(1.570796*bend)))*(1-across)
    var y=min(q,Float32(0.306))+fullness-0.306+0.061*(2-across)*across
    # Compress the foam at the welt. Bias creases toward the corners and
    # draw the top inward where the cushions meet a loose seat back.
    var stitch=exp(-1360*(q-0.361)*(q-0.361))
    r-=0.006*stitch
    var fold=0.004*sin(23*t+4*v)+0.002*cos(37*t-6*v)+0.004*sin(11*t+6*v)
    r+=fold*(1-across)*0.39
    var top=Float32(1 if v>0 else -1)
    var point=p*r
    var sag=exp(-17*(point.x*point.x+(point.z+0.058)*(point.z+0.058)))
    var gather=(0.67+0.32*cos(t*4+1.15))*exp(-7*across)
    y+=(-0.036*sag+fold*gather*3.6)*min(q*2,Float32(1))
    return Vec3(point.x,top*y,point.z)


def seat_pad()->NativeMesh:
    # A single seam-welded shell, including both caps.
    comptime N=56
    comptime H=24
    var m=NativeMesh()
    for j in range(H+1):
        var v=Float32(j-H//2)/13
        for i in range(N):
            var t=Float32(i)*2*_PI/N
            var p=_pad_point(t,v)
            var a=(_pad_point(t+0.001,v)-_pad_point(t-0.001,v))*500
            var b=(_pad_point(t,v+0.001)-_pad_point(t,v-0.001))*500
            _emit(m,p,b.cross(a).normalized())
            if j>0:
                var c=j*N+i;var d=j*N+(i+1)%N
                _quad(m,c-N,c,d,d-N)
    for k in [-1,1]:
        var pole=m.vertex_count()
        var start=0 if k<0 else H*N
        _emit(m,Vec3(0,0.466*Float32(k),0),Vec3(0,Float32(k),0))
        for i in range(N):
            m.indices.append(start+i);m.indices.append(start+(i-k+N)%N);m.indices.append(pole)
    return m^


def seat_piping()->NativeMesh:
    # Both cords share a single draw instance. The cord radius is ~4 mm
    # for a 0.8 m x 0.2 m seat and follows the compression line exactly.
    comptime N=56
    comptime W=6
    var m=NativeMesh()
    for k in [-1,1]:
        var first=m.vertex_count()
        for i in range(N):
            var t=Float32(i)*2*_PI/N
            var p=_pad_point(t,Float32(k)*0.361)
            var b=_rim(t+0.009)-_rim(t-0.009)
            var outward=Vec3(b.z,0,-b.x).normalized()
            for j in range(W):
                var a=Float32(j)*2*_PI/W
                var n=outward*cos(a)+Vec3(0,sin(a)*0.25,0)
                _emit(m,p+outward*(0.0043+0.005*cos(a))+Vec3(0,0.019*sin(a),0),n.normalized())
        for i in range(N):
            for j in range(W):
                var a=first+i*W
                var b=first+(i+1)%N*W
                var k2=(j+1)%W
                _quad(m,a+j,a+k2,b+k2,b+j)
    return m^


def _towel(u:Float32,t:Float32)->Vec3:
    # From the short rear panel up and over a horizontal rail, then down
    # the longer front, stitched face. +X faces the viewer, Z spans the rod.
    var turn=min(Float32(1),max(Float32(0),(t-0.39)/0.13))
    var rear=max(Float32(0),(0.39-t)/0.39)
    var drape=max(Float32(0),(t-0.52)/0.48)
    var wave=cos(7.217*u+0.65*cos(3.62*t+u)+0.451*cos(5*u))*0.074+0.058*sin(13.491*u+2.1*t)
    var rib=0.036*exp(-15400*(t-0.938)*(t-0.938))+0.029*exp(-18090*(t-0.959)*(t-0.959))
    var x=-0.218*cos(_PI*turn)+(0.047+wave)*drape-wave*rear+rib
    var z=u*(0.471+0.017*drape)+0.018*wave*sin(9*t)
    var y=0.438+0.054*sin(_PI*turn)-drape*0.911-rear*0.727+(0.016*sin(5.3*u)+wave*0.059)*(drape+rear)
    return Vec3(x,y,z)


def _linen(u:Float32,v:Float32)->Vec3:
    # Slightly off-square folded edge, rolled under by the weight of the sheet.
    var a=sin(7.63*v+0.416*u)+0.571*sin(19.4*v+0.861*u)
    var end=min(Float32(1),max(Float32(0),(u-0.661)/0.339))
    var side=max(Float32(0),(abs(v)-0.742)/0.258)
    var angle=min(Float32(1),side*1.49)*1.570796
    var z=min(abs(v),Float32(0.742))*0.585+0.052*sin(angle)
    var x=min(u,Float32(0.661))*0.492+0.098*sin(end*_PI)+0.029*a+0.036*v
    var fold=0.024*sin(14.01*u+8*v+1.97*a)+0.017*sin(33.27*v+0.819*u)+0.033*a
    var valley=exp(-610*(u-0.52)*(u-0.52))
    var y=0.285+fold-0.031*valley-0.16*(1-cos(_PI*end))-0.341*(1-cos(angle))-0.103*side
    return Vec3(x,y,z*Float32(-1 if v<0 else 1))


def hand_towel()->NativeMesh:
    var m=NativeMesh()
    for i in range(25):
        for j in range(33):
            var u=Float32(i-12)/12
            var v=Float32(j)/32
            var du=(_towel(u+0.001,v)-_towel(u-0.001,v))*500
            var dv=(_towel(u,v+0.001)-_towel(u,v-0.001))*500
            _emit(m,_towel(u,v),du.cross(dv).normalized())
            if i*j>0:
                var k=i*33+j
                _quad(m,k-34,k-1,k,k-33)
    return m^


def linen_fold()->NativeMesh:
    var m=NativeMesh()
    for i in range(33):
        for j in range(65):
            var u=Float32(i-16)/16
            var v=Float32(j-32)/32
            var du=(_linen(u+0.001,v)-_linen(u-0.001,v))*500
            var dv=(_linen(u,v+0.001)-_linen(u,v-0.001))*500
            _emit(m,_linen(u,v),dv.cross(du).normalized())
            if i*j>0:
                var k=i*65+j
                _quad(m,k-66,k-1,k,k-65)
    return m^


def latte_cup()->NativeMesh:
    # Glazed stoneware shell. A continuous inner face meets the foot at two
    # poles, so the coffee can sit visibly below the rolled top edge.
    comptime N=24
    var r:List[Float32]=[0.21,0.311,0.348,0.385,0.445,0.48,0.499,0.491,0.463,0.447,0.433,0.392,0.311,0.208]
    var h:List[Float32]=[-0.499,-0.493,-0.459,-0.323,-0.096,0.213,0.474,0.493,0.494,0.472,0.218,-0.134,-0.321,-0.371]
    var m=NativeMesh()
    for j in range(len(r)):
        var lo=max(0,j-1);var hi=min(len(r)-1,j+1)
        for i in range(N):
            var a=Float32(i)*2*_PI/N
            var n=Vec3(cos(a)*(h[hi]-h[lo]),r[lo]-r[hi],sin(a)*(h[hi]-h[lo]))
            _emit(m,Vec3(r[j]*cos(a),h[j],r[j]*sin(a)),n.normalized())
            if j>0:
                var p=j*N+i;var q=j*N+(i+1)%N
                _quad(m,p-N,p,q,q-N)
    for sign in [-1,1]:
        var pole=m.vertex_count()
        var base=0 if sign<0 else (len(r)-1)*N
        _emit(m,Vec3(0,Float32(-0.499 if sign<0 else -0.397),0),Vec3(0,Float32(sign),0))
        for i in range(N):
            m.indices.append(base+i);m.indices.append(base+(i-sign+N)%N);m.indices.append(pole)
    return m^
