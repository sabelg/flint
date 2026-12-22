"""Lateen coasters, cargo slings, moorings and salt works along the brine channels."""
from std.math import abs, cos, max, pow, sin, sqrt
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr
from city import TAU, BONE, DARK, GOLD, STONE, WOOD, box, cloth, face, hip
from lagoon import ART, reflection

def rope(mut m:MeshBuilder,a:Vec3,b:Vec3,r:Float32,col:UInt32):
    m.add_cylinder(a,b,r,r,segments=5,color=col)

def hull_point(x:Float32,z:Float32,size:Float32,t:Float32,side:Float32,h:Float32) -> Vec3:
    # A lean entry flares toward the bow. The garboard is narrower than the rail.
    var beam=.045+1.57*pow(max(Float32(0),sin(t*3.141593)),Float32(.67))*(1.10-.17*t)
    var sheer=.98+.43*pow(abs(2*t-1),Float32(2.5))+.18*t*t
    var width=beam*(.28+.72*sqrt(h))
    return Vec3(x+((t-.5)*10+(t-.5)*.52*h)*size,
                -.18+(sheer+.18)*h*size,z+side*width*size)

def barrel(mut m:MeshBuilder,p:Vec3,size:Float32):
    m.add_cylinder(p,p+Vec3(0,.52*size,0),.34*size,.41*size,segments=12,color=0xff947857)
    m.add_cylinder(p+Vec3(0,.52*size,0),p+Vec3(0,size,0),.41*size,.34*size,segments=12,color=0xffa38663)
    for j in range(3):
        var h=Float32(j)*.36+.10
        var radius=(.36+.055*sin(h*3.14159))*size
        m.add_cylinder(p+Vec3(0,h*size,0),p+Vec3(0,(h+.045)*size,0),
                       radius,radius,segments=12,color=0xff555955)

def sail_point(t:Float32,v:Float32,low:Vec3,peak:Vec3,clew:Vec3,size:Float32) -> Vec3:
    var edge=low+(peak-low)*t
    var belly=sin(3.141593*t)*sin(3.141593*v)
    var p=edge+(clew-(edge))*v
    # The clew pulls the seams into a fan; the leech bows under the breeze.
    return p+Vec3(-.16*belly*size,-.26*sin(v*3.141593)*t*size,
                  (1.06*belly+.13*sin(t*9.8)*sin(3.141593*v))*size)

def sail(mut m:MeshBuilder,low:Vec3,peak:Vec3,clew:Vec3,size:Float32,k:Int):
    var cloth_tint=UInt32(0xffe1ceab)
    if k%4==0: cloth_tint=0xffbd8974
    if k%4==2: cloth_tint=0xffcbc7b3
    for panel in range(10):
        var t=Float32(panel)/10
        var u=Float32(panel+1)/10
        var col=cloth_tint-UInt32((panel+k)%3)*0x00040303
        for strip in range(5):
            var v=Float32(strip)/5
            var w=Float32(strip+1)/5
            var a=sail_point(t,v,low,peak,clew,size)
            var b=sail_point(u,v,low,peak,clew,size)
            var c=sail_point(u,w,low,peak,clew,size)
            var d=sail_point(t,w,low,peak,clew,size)
            var pn=(b-a).cross(d-a).normalized()
            var i=m.add_vertex(a,pn,.503+t*.492,.004+v*.488,col)
            _=m.add_vertex(b,pn,.503+u*.492,.004+v*.488,col)
            _=m.add_vertex(c,pn,.503+u*.492,.004+w*.488,col)
            _=m.add_vertex(d,pn,.503+t*.492,.004+w*.488,col)
            m.add_quad(i,i+1,i+2,i+3)
            if panel%2==0 and strip<4:
                rope(m,a,d,.012*size,0xffc0af91)
    for j in range(8):
        var a=Float32(j)/8
        var b=Float32(j+1)/8
        rope(m,sail_point(1,a,low,peak,clew,size),sail_point(1,b,low,peak,clew,size),.023*size,0xffb5a883)

def skiff(mut m:MeshBuilder,x:Float32,z:Float32,size:Float32,k:Int):
    var paint=cloth(k)
    for i in range(14):
        var t=Float32(i)/14
        var u=Float32(i+1)/14
        for side in range(2):
            var s=Float32(2*side-1)
            for strake in range(6):
                var h=Float32(strake)/6
                var h2=Float32(strake+1)/6
                var a=hull_point(x,z,size,t,s,h)
                var b=hull_point(x,z,size,u,s,h)
                var c=hull_point(x,z,size,u,s,h2)
                var d=hull_point(x,z,size,t,s,h2)
                var timber=UInt32(0xff8c6950)+UInt32((i//3+strake+k)%3)*0x00060403
                if strake==0: timber=0xff635951
                if strake==4: timber=paint
                if strake==5: timber=0xffc2a674
                face(m,a,b,c,d,timber,3)
                if strake==5:
                    rope(m,c,d,.058*size,0xff7c654f)
        var left=hull_point(x,z,size,t,-1,.78)
        var right=hull_point(x,z,size,t,1,.78)
        var left2=hull_point(x,z,size,u,-1,.78)
        var right2=hull_point(x,z,size,u,1,.78)
        face(m,left,left2,right2,right,0xffaf8863-UInt32(i%2)*0x00070402,3)
        if i%3==1 and i>1 and i<11:
            box(m,(left.x+left2.x)*.5,left.y+.03*size,z,.20*size,.12*size,(right.z-left.z)*.91,WOOD)
    var mast=Vec3(x-.48*size,0,z)
    var top=mast+Vec3(.21*size,9.8*size,0)
    m.add_cylinder(mast,top,.15*size,.075*size,segments=9,color=0xff826d51)
    var low=mast+Vec3(-3.75*size,3.35*size,-.11*size)
    var peak=mast+Vec3(2.45*size,11.25*size,-.11*size)
    var clew=mast+Vec3(3.65*size,2.05*size,1.0*size)
    m.add_cylinder(low,peak,.115*size,.070*size,segments=8,color=0xff8b7556)
    if k%4==0:
        # A coaster unloading salt has canvas lashed to its yard.
        for i in range(9):
            var a=low+(peak-low)*(Float32(i)/9)
            var b=low+(peak-low)*(Float32(i+1)/9)
            rope(m,a-Vec3(0,.08*size,0),b-Vec3(0,.08*size,0),(.14+.07*sin(Float32(i)*.6))*size,0xffc9b398)
            rope(m,a,a+(peak-low)*.009,.20*size,0xff87745b)
    else:
        sail(m,low,peak,clew,size,k)
        rope(m,clew,hull_point(x,z,size,.88,1,.98),.036*size,0xffa89371)
    for side in range(2):
        var end=hull_point(x,z,size,.15+Float32(side)*.66,Float32(2*side-1),1)
        rope(m,top,end,.035*size,0xff8c795e)
        rope(m,mast+Vec3(0,7.2*size,0),end+Vec3(-.35*size,0,0),.025*size,0xff907d65)
    rope(m,top,low,.039*size,0xff9e8866)
    barrel(m,Vec3(x-2.0*size,.87*size,z+.25*size),.68*size)
    box(m,x-1.14*size,.86*size,z-.48*size,.90*size,.49*size,.63*size,0xffaf966e)

def crane(mut m:MeshBuilder,x:Float32,z:Float32,s:Float32):
    box(m,x,4,z,.64,7,.64,WOOD)
    var tip=Vec3(x+s*5.2,11.5,z)
    rope(m,Vec3(x,8.5,z),tip,.22,WOOD)
    rope(m,Vec3(x,12.2,z),tip,.08,DARK)
    rope(m,tip,Vec3(tip.x,5.7,z),.055,DARK)
    box(m,tip.x,4.2,z,1.7,1.5,1.5,WOOD)
    box(m,tip.x,4.9,z,1.75,.13,1.55,GOLD)
    box(m,x,10.9,z,.43,1.5,.43,WOOD)
    rope(m,Vec3(x,5,z+.90),Vec3(x,9,z),.13,WOOD)
    rope(m,Vec3(x-s*2.4,4,z),Vec3(x,8.1,z),.17,WOOD)
    # Double purchase, iron sheaves, an axle and the hand-spoked belaying drum.
    m.add_cylinder(tip-Vec3(0,0,.20),tip+Vec3(0,0,.20),.30,.30,segments=12,color=0xff585b55)
    rope(m,tip+Vec3(.27*s,0,0),Vec3(tip.x+.27*s,6.25,z),.057,0xffc0a77f)
    rope(m,Vec3(tip.x+.27*s,6.25,z),Vec3(tip.x,5.7,z),.055,0xffb4a182)
    for end in range(2):
        var peg=Vec3(x+Float32(2*end-1)*.81*s,4,z+1.18)
        box(m,peg.x,peg.y,peg.z,.24,1.14,.38,WOOD)
    var hub=Vec3(x,5.03,z+1.18)
    m.add_cylinder(hub-Vec3(.78,0,0),hub+Vec3(.78,0,0),.32,.32,segments=14,color=0xff998567)
    for n in range(6):
        var a=TAU*Float32(n)/6
        var delta=Vec3(0,cos(a)*.58,sin(a)*.58)
        rope(m,hub+Vec3(.99*s,0,0),hub+Vec3(.99*s,0,0)+delta,.048,WOOD)
    barrel(m,Vec3(x-1.42*s,4,z+2.22),1.15)
    barrel(m,Vec3(x-2.46*s,4,z+1.68),.92)
    # A coil around a mushroom bollard reads at human eye height along the wharf.
    var bollard=Vec3(x+1.12*s,4,z+2.45)
    m.add_cylinder(bollard,bollard+Vec3(0,.61,0),.24,.19,segments=10,color=DARK)
    m.add_cylinder(bollard+Vec3(0,.61,0),bollard+Vec3(0,.75,0),.32,.28,segments=10,color=WOOD)
    for n in range(26):
        var a=Float32(n)*.56
        var b=a+.56
        var ra=.31+Float32(n)*.015
        var rb=ra+.015
        rope(m,bollard+Vec3(cos(a)*ra,.07,sin(a)*ra),bollard+Vec3(cos(b)*rb,.07,sin(b)*rb),.037,0xffac997a)

def vessel(mut stage:Stage3D,x:Float32,z:Float32,size:Float32,k:Int,tex:Int):
    var hull=MeshBuilder(double_sided=True)
    skiff(hull,0,0,size,k)
    var mesh=hull^.finish()
    var paint=mat_pbr(Vec3(1,1,.98),roughness=.75,albedo_tex=tex)
    var boat=stage.add(mesh,paint,pos=Vec3(x,0,z),name="Moored coaster")
    _=reflection(stage,mesh,paint,Vec3(x,0,z),name="Coaster reflection")
    var child=stage.load_model(ART+"people/deckhand.glb",parent=boat)
    if child>=0:
        stage.set_pos(child,Vec3(2.04*size,.95*size,0))
        stage.set_rot(child,Vec3(0,-48+Float32(k%3)*14,0))

def harbour(mut stage:Stage3D,mut m:MeshBuilder) raises:
    var tex=stage.load_texture(ART+"chandlery.jpg")
    for i in range(6):
        var x=Float32(2*(i%2)-1)*Float32(23+(i//2)*20)
        var z=Float32(66+i%3*2)
        vessel(stage,x,z,1+.10*Float32(i%3),i+1,tex)
        if i%2==0: crane(m,x,56,1)
        rope(m,Vec3(x-4,.85,z),Vec3(x-5,4.1,59),.07,WOOD)
    for side in range(2):
        var s=Float32(2*side-1)
        for i in range(3):
            var z=Float32(i-1)*31
            vessel(stage,s*82,z,1.10,i+side,tex)
            box(m,s*78,3.5,z,6,.5,12,WOOD)
            crane(m,s*77,z,s)

def kilns(mut m:MeshBuilder,mut deco:MeshBuilder):
    for i in range(14):
        var side=Float32(2*(i%2)-1)
        var x=side*Float32(95+(i*29)%69)
        var z=Float32(-95+(i*41)%139)
        var w=Float32(5+i%4)
        box(m,x,-.31,z,w+2,.63,6.8,STONE)
        box(deco,x,.32,z,w,3.4,5.7,0xffd9d1bc,0)
        hip(deco,x,3.72,z,w+1,6.5,1.75,0xffab9ca0)
        box(m,x+w*.52,.32,z-2,1.4,7+Float32(i%4),1.5,STONE)
        var chimney=Vec3(x+w*.52,7.3+Float32(i%4),z-2)
        box(m,chimney.x,chimney.y,chimney.z,1.75,.28,1.75,STONE)
        m.add_cylinder(chimney+Vec3(0,.28,0),chimney+Vec3(0,1.66,0),.62,.42,segments=14,color=0xffa77f6d)
        for j in range(3):
            var base=Vec3(x-w*.76-Float32(j)*1.95,-.31,z+Float32(j%2)*1.8)
            var peak=base+Vec3(.3,2.0+Float32((j+i)%3)*.55,.2)
            m.add_cylinder(base,peak,2.2+Float32(j%2)*.65,.15,segments=10,color=0xffe0d5ba)
