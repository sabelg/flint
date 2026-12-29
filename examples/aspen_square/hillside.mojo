"""Indexed relief, far-canopy spruce and closed roof volume for Aspen Square.

These are catalog primitives and have no dependency on the scene or its kit.
Hillside planting uses the same height function as the terrain grid.
"""
from std.math import abs, cos, sin
from flint.assets.model import NativeMesh
from flint.core.math import Vec3

comptime _turn=Float32(6.283185307)


def relief(u:Float32,v:Float32) -> Float32:
    # A tilted ridge with gentle skirts, carved by 3 converging gullies.
    var x=u*2
    var z=v*2
    var core=z-0.092*sin(x*4.191)+0.12*x+0.138*sin(x*2.141+1.715)
    var ridge=0.889+0.062*cos(x*7.362)+0.052*cos(x*11.261-1.12)
    var soft=max(Float32(0),1-x*x)*max(Float32(0),1-z*z)
    var corrugation=abs(sin(x*13.944+z*5.618+sin(z*8.095))*sin(x*6.064-z*2.19))
    var channel=0.103*corrugation+0.041*abs(sin(x*28.81+z*11.062+cos(x*8.614+z*7.021)))
    var flank=max(Float32(0),1-0.819*abs(core))
    return soft*(ridge*flank+0.036*cos(23.27*x-21.081*z)-channel+0.069)


def _point(mut m:NativeMesh,p:Vec3,n:Vec3):
    m.positions.append(p.x)
    m.positions.append(p.y)
    m.positions.append(p.z)
    m.normals.append(n.x)
    m.normals.append(n.y)
    m.normals.append(n.z)


def foothill() -> NativeMesh:
    var m=NativeMesh()
    comptime Rows=42
    comptime Columns=54
    for i in range(Rows+1):
        var v=Float32(i)/Float32(Rows)-0.5
        for j in range(Columns+1):
            var u=Float32(j)/Float32(Columns)-0.5
            var du=(relief(u+0.005,v)-relief(u-0.005,v))*100
            var dv=(relief(u,v+0.005)-relief(u,v-0.005))*100
            _point(m,Vec3(u,relief(u,v)-0.5,v),Vec3(-du,1,-dv).normalized())
            if i>0 and j>0:
                var a=i*(Columns+1)+j
                var b=a-Columns-1
                if (i+j)%2==0:
                    for k in [b-1,a-1,a,b-1,a,b]:
                        m.indices.append(k)
                else:
                    for k in [b-1,a-1,b,a-1,a,b]:
                        m.indices.append(k)
    # Close the skirt beneath grade with a low fan. The exposed surface is
    # unchanged and each perimeter edge now has exactly two incident faces.
    var base=m.vertex_count()
    _point(m,Vec3(0,-0.55,0),Vec3(0,-1,0))
    for i in range(Rows):
        var j=i*(Columns+1)
        var k=j+Columns
        for n in [base,j+Columns+1,j,base,k,k+Columns+1]:
            m.indices.append(n)
    for j in range(Columns):
        var k=Rows*(Columns+1)+j
        for n in [base,j,j+1,base,k+1,k]:
            m.indices.append(n)
    return m^


def timberline_fir() -> NativeMesh:
    # Closed tapered trunk and 51 individual four-sided bough sprays.
    # Rotating each course avoids a synthetic stack of identical cones.
    var m=NativeMesh()
    for j in range(6):
        var a=_turn*Float32(j)/6
        var axis=Vec3(cos(a),0,sin(a))
        _point(m,Vec3(0,-0.5,0)+axis*0.042,axis)
        _point(m,Vec3(0,0.479,0)+axis*0.008,axis)
        var p=j*2
        var q=(p+2)%12
        for k in [p,p+1,q,q,p+1,q+1]:
            m.indices.append(k)
    for j in range(1,5):
        for k in [0,j*2,j*2+2,1,j*2+3,j*2+1]:
            m.indices.append(k)
    for j in range(51):
        var t=Float32(j)/51
        var a=Float32(j)*2.399963+0.121*sin(7*t+2.63*Float32(j))
        var axis=Vec3(cos(a),0,sin(a))
        var across=Vec3(-sin(a),0,cos(a))
        var r=(0.472-0.391*t)*(0.847+0.138*sin(14*t+a*3.471))
        var center=Vec3(0,-0.189+0.698*t,0)
        var tip=center+axis*r-Vec3(0,0.078+0.216*r,0)
        var width=0.334+0.096*cos(4.821*a)
        var left=center+axis*(r*0.479)-across*(r*width)-Vec3(0,0.073+r*0.231,0)
        var right=center+axis*(r*0.663)+across*(r*width)-Vec3(0,0.054+r*0.149,0)
        var first=m.vertex_count()
        _point(m,center,(axis+Vec3(0,0.73,0)).normalized())
        _point(m,left,(axis-across*0.784+Vec3(0,0.327,0)).normalized())
        _point(m,tip,(axis+Vec3(0,0.446,0)).normalized())
        _point(m,right,(axis+across*0.618+Vec3(0,0.576,0)).normalized())
        for k in [0,2,1,0,3,2,0,1,3,3,1,2]:
            m.indices.append(first+k)
    return m^


def gable() -> NativeMesh:
    # Ridge along local x, full width at y=-0.5, apex at y=0.5.
    var m=NativeMesh()
    for side in [-1,1]:
        var a=Float32(side)
        _point(m,Vec3(0.5*a,-0.5,-0.5),Vec3(a,0,0))
        _point(m,Vec3(0.5*a,0.5,0),Vec3(a,0,0))
        _point(m,Vec3(0.5*a,-0.5,0.5),Vec3(a,0,0))
    for k in [0,2,1,3,4,5,0,1,3,3,1,4,1,2,4,4,2,5,0,3,2,2,3,5]:
        m.indices.append(k)
    return m^
