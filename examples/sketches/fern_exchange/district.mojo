"""The raised market terrace and its perimeter of clerestory glazing."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from craft import PI, IRON, BRASS, OXIDE, arch, block, quad, rod

def envelope(mut m: MeshBuilder,mut windows: MeshBuilder,mut panes: MeshBuilder):
    block(m,0,-.65,.5,100,.82,39,0xff414541)
    block(m,0,-.15,-.5,18.3,.29,17.42,0xff756c5f)
    for side in range(2):
        var s=Float32(2*side-1)
        for i in range(10):
            var z=Float32(i)*1.48-9.1
            var a=Vec3(s*8.27,4.45,z)
            var b=a+Vec3(0,0,1.46)
            quad(windows,a,b,b+Vec3(0,2.94,0),a+Vec3(0,2.94,0),0xffb2c4ba)
            rod(m,a,a+Vec3(0,2.97,0),.066,IRON)
            rod(m,a,a+Vec3(0,0,1.49),.096,IRON)
            rod(m,a+Vec3(0,1.29,0),b+Vec3(0,1.29,0),.047,OXIDE)
            rod(m,a+Vec3(0,2.96,0),b+Vec3(0,2.96,0),.071,IRON)
        # Raised soil along the foot of the shops, with a dark inner border.
        block(m,s*7.49,.10,-1.48,1.03,.20,12.95,0xff514236)
        block(m,s*6.96,.125,-1.48,.09,.25,12.95,OXIDE)
        for j in range(9):
            var z=Float32(j)*1.6-8.1
            block(m,s*8.39,.14,z,.23,.28,1.58,BRASS)
        # Rear upper windows also flank the gate.
        for j in range(4):
            var x=s*(2.35+Float32(j)*1.46)
            var a=Vec3(x,4.46,-8.70)
            var b=a+Vec3(s*1.44,0,0)
            quad(windows,a,b,b+Vec3(0,2.42,0),a+Vec3(0,2.42,0),0xffa5b7ab)
            rod(m,a,a+Vec3(0,2.48,0),.085,IRON)
            for k in range(3):
                var off=Vec3(0,Float32(k)*1.22,0)
                rod(m,a+off,b+off,.065,IRON)
    # Overhead ribs cover the rear concourse and cast a broken shadow into the stalls.
    for i in range(4):
        var z=Float32(-14+i*3)
        arch(m,0,4.60,z,8.29,3.24,.10,IRON)
        if i==3: continue
        for j in range(20):
            var a=PI*Float32(j)/20
            var b=PI*Float32(j+1)/20
            var p=Vec3(8.29*cos(a),4.60+3.24*sin(a),z)
            var q=Vec3(8.29*cos(b),4.60+3.24*sin(b),z)
            var d=Vec3(0,0,3)
            rod(m,p,p+d,.038,OXIDE)
            quad(panes,p,p+d,q+d,q,0xffc7c7b4)

    # A bank of north lights over the seed merchant catches warm daylight
    # behind the darker near canopy, as in a sawtooth greenhouse roof.
    for row in range(3):
        var z= -12.4+Float32(row)*2.52
        for j in range(7):
            var u=Float32(j)/7
            var v=Float32(j+1)/7
            var a=Vec3(2.6+6.4*u,5.1+1.82*sin(u*PI*.69),z)
            var b=Vec3(2.6+6.4*v,5.1+1.82*sin(v*PI*.69),z)
            var d=Vec3(0,0,2.51)
            quad(windows,a,b,b+d,a+d,0xfff3e5cb)
            rod(m,a,a+d,.044,IRON)
            rod(m,a,b,.056,IRON)
