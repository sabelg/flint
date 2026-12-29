"""Colored, editable architectural meshes for Three Rivers."""
from std.math import abs, cos, floor, max, min, sin
from flint.assets.model import NativeMesh
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3

comptime TIMBER = UInt32(0xff593d33)
comptime CREAM = UInt32(0xffffe0a4)
comptime TILE = UInt32(0xff466c80)
comptime RED = UInt32(0xffab4833)
comptime STONE = UInt32(0xffa69b85)
comptime GOLD = UInt32(0xffe8ac56)

def block(mut m: MeshBuilder, x: Float32, y: Float32, z: Float32, w: Float32, h: Float32, d: Float32, col: UInt32):
    m.add_beveled_box(Vec3(x,y,z), Vec3(w,h,d)*.5, bevel=.028, color=col)

def beam(mut m: MeshBuilder, a: Vec3, b: Vec3, r: Float32, col: UInt32):
    m.add_cylinder(a,b,r,r,segments=6,color=col)

def face(mut m: MeshBuilder, a: Vec3,b: Vec3,c: Vec3,d: Vec3,col: UInt32):
    var normal=(b-a).cross(c-a).normalized()
    var start=m.add_vertex(a,normal,0,0,col)
    _=m.add_vertex(b,normal,0,1,col)
    _=m.add_vertex(c,normal,1,1,col)
    _=m.add_vertex(d,normal,1,0,col)
    m.add_quad(start,start+1,start+2,start+3)

def pebble(mut m: MeshBuilder, p: Vec3, size: Vec3, col: UInt32):
    m.add_ellipsoid(p,size,rings=3,segments=7,color=col)

def roof(mut m: MeshBuilder,x: Float32,y: Float32,z: Float32,w: Float32,d: Float32,rise: Float32,style: Int):
    var col=UInt32(0xffa64d37) if style==0 else (TILE if style==1 else UInt32(0xff414f65))
    var edge=UInt32(0xffdf9963) if style==0 else UInt32(0xff80999a)
    # Each slope is a ruled surface. The tiled roofs flare at all four corners.
    for side in range(2):
        var sign=Float32(2*side-1)
        for i in range(14):
            var u=Float32(i)/7-1
            var v=Float32(i+1)/7-1
            var points=List[Vec3]()
            for band in range(3):
                var t=Float32(band)/2
                for j in range(2):
                    var q=u if j==0 else v
                    var hip=Float32(0) if style==0 else .36
                    var lift=Float32(0) if style==0 else .24*q*q*q*q*t
                    var p=Vec3(x+q*w*(1-hip*(1-t)),y+rise*(1-t)*(1-t*.55)+lift,z+sign*d*t)
                    points.append(p)
            var stripe=col if i%3!=0 else col+0x00070807
            for j in range(2):
                var a=2*j
                if side==1:
                    face(m,points[a],points[a+2],points[a+3],points[a+1],stripe)
                else:
                    face(m,points[a+1],points[a+3],points[a+2],points[a],stripe)
            beam(m,points[4],points[5],.045,edge)
            if style!=0 and i%2==0:
                beam(m,points[0],points[2],.033,edge)
                beam(m,points[2],points[4],.033,edge)
        for end in range(2):
            var sg=Float32(2*end-1)
            var hip=Float32(1) if style==0 else .64
            var peak=Vec3(x+sg*w*hip,y+rise,z)
            var eave=Vec3(x+sg*w,y+(Float32(.24) if style!=0 else Float32(0)),z+sign*d)
            var eave_center=Vec3(x+sg*w,y,z)
            # Gable or hip end, visible from either side.
            face(m,peak,eave,eave_center,eave_center,col)
            face(m,peak,eave_center,eave,eave,col)
    for side in range(2):
        var sg=Float32(2*side-1)
        for row in range(1,2):
            var t=Float32(row)/6
            var run=w*(1-(Float32(0) if style==0 else Float32(.36))*(1-t))
            var y0=y+rise*(1-t)*(1-t*.55)+.018
            for segment in range(4):
                var u=Float32(segment)*.5-1
                var v=u+.5
                var bend=Float32(0) if style==0 else .24*t
                beam(m,Vec3(x+run*u,y0+bend*u*u*u*u,z+sg*d*t),Vec3(x+run*v,y0+bend*v*v*v*v,z+sg*d*t),.022,edge)
    var ridge=w*(Float32(1) if style==0 else Float32(.67))
    beam(m,Vec3(x-ridge,y+rise,z),Vec3(x+ridge,y+rise,z),.085,edge)
    if style!=0:
        for k in range(2):
            var sg=Float32(2*k-1)
            beam(m,Vec3(x+sg*ridge,y+rise,z),Vec3(x+sg*(ridge+.22),y+rise+.16,z),.085,edge)

def house(mut m: MeshBuilder,x: Float32,z: Float32,style: Int,tower: Bool=False):
    var h=Float32(2.45) if tower else Float32(1.48)
    var w=Float32(2.8) if tower else Float32(2.35)
    var wood=RED if style==1 else TIMBER
    block(m,x,.16,z,w+.25,.32,2.01,STONE)
    block(m,x,h*.5+.26,z,w,h,1.78,CREAM if style!=2 else 0xffe8d2ad)
    if tower:
        for j in range(3):
            var xx=x+(Float32(j)-1)*.68
            block(m,xx,h-.11,z+.915,.46,.58,.043,0xff515d58)
            for pane in range(2):
                block(m,xx+(Float32(pane)-.5)*.225,h-.11,z+.944,.028,.58,.025,wood)
            block(m,xx,h-.11,z+.949,.46,.035,.028,wood)
        block(m,x,h-.52,z+.93,w+.10,.10,.14,wood)
    for k in range(3):
        var px=x+(Float32(k)-1)*(w*.5-.055)
        block(m,px,.28+h*.5,z+.9,.095,h+.02,.085,wood)
        block(m,px,.28+h*.5,z-.9,.095,h+.02,.085,wood)
    for side in range(2):
        var px=x+Float32(2*side-1)*w*.25
        block(m,px,1.1,z+.926,.54,.55,.055,0xff526764)
        block(m,px,1.1,z+.97,.032,.56,.035,CREAM)
        block(m,px,1.1,z+.97,.55,.035,.035,CREAM)
        if style==0:
            beam(m,Vec3(px-.23,h+.19,z+.92),Vec3(px+.23,h-.14,z+.92),.035,wood)
        if style==1:
            pebble(m,Vec3(px,h+.04,z+1.1),Vec3(.14,.22,.14),0xffe66240)
    # Shutters, side bracing and a planted window box read at the street camera.
    for s in range(2):
        var side=Float32(2*s-1)
        var end=x+side*(w*.5+.014)
        block(m,end,h*.54+.25,z,.065,h,.08,wood)
        block(m,end,1.11,z+.43,.064,.49,.44,0xff526764)
        beam(m,Vec3(end,.55,z-.81),Vec3(end,h+.19,z-.03),.045,wood)
        var px=x+side*w*.25
        for j in range(2):
            block(m,px+Float32(2*j-1)*.34,1.10,z+.967,.105,.55,.05,wood)
        block(m,px,.82,z+1,.69,.10,.19,TIMBER)
        for j in range(5):
            pebble(m,Vec3(px+Float32(j-2)*.109,.9,z+1),Vec3(.084,.075,.086),0xff6f9254)
            if j%2==0: pebble(m,Vec3(px+Float32(j-2)*.11,.962,z+1.02),Vec3(.05,.046,.044),0xffe49361)
    block(m,x,.70,z+.94,.46,.88,.08,wood)
    for j in range(4):
        block(m,x+Float32(j)*.094-.14,.69,z+.993,.084,.77,.024,wood)
    block(m,x+.13,.72,z+1.024,.06,.056,.036,GOLD)
    for side in range(2):
        var px=x+Float32(2*side-1)*.61
        beam(m,Vec3(px,.25,z+1.03),Vec3(px,1.32,z+1.03),.047,wood)
    roof(m,x,1.34,z+1.015,.80,.37,.26,style)
    block(m,x,.20,z+1.06,.76,.12,.39,STONE)
    block(m,x,.53,z,w+.05,.12,1.86,wood)
    block(m,x,h+.23,z,w+.22,.14,1.95,wood)
    roof(m,x,h+.31,z,w*.5+.37,1.17,Float32(.92 if style==0 else .79),style)
    if tower:
        block(m,x,h+1.16,z,1.49,.78,1.17,wood)
        block(m,x,h+1.23,z+.60,.82,.40,.07,0xffae9270)
        for j in range(5):
            block(m,x-.33+Float32(j)*.165,h+1.23,z+.654,.041,.42,.045,wood)
        block(m,x,h+1.23,z+.658,.84,.037,.04,wood)
        roof(m,x,h+1.6,z,1.22,.92,.85,style)
        if style==0:
            # The visible face is set into the belfry, with a separate brass bezel and hands.
            var cy=h+1.22
            m.add_cylinder(Vec3(x,cy,z+.67),Vec3(x,cy,z+.715),.29,.29,segments=32,color=TIMBER)
            m.add_cylinder(Vec3(x,cy,z+.718),Vec3(x,cy,z+.73),.252,.252,segments=32,color=0xffd9c9a6)
            for tick in range(12):
                var angle=Float32(tick)*.523599
                beam(m,Vec3(x+.207*sin(angle),cy+.207*cos(angle),z+.741),Vec3(x+.233*sin(angle),cy+.233*cos(angle),z+.741),.009,TIMBER)
            beam(m,Vec3(x,cy,z+.748),Vec3(x-.105,cy+.098,z+.748),.014,TIMBER)
            beam(m,Vec3(x,cy,z+.752),Vec3(x+.137,cy+.13,z+.752),.009,TIMBER)
        else:
            block(m,x,h+.92,z+.74,1.77,.09,.37,wood)
            for rail in range(7):
                block(m,x-.77+Float32(rail)*.256,h+1.04,z+.88,.045,.25,.05,wood)
            block(m,x,h+1.17,z+.88,1.66,.046,.075,wood)
        if style==2:
            beam(m,Vec3(x,h+2.35,z),Vec3(x,h+2.94,z),.048,GOLD)
    elif style==0:
        block(m,x-.64,h+1.08,z-.30,.37,1,.34,0xffa57962)

def palisade(mut m: MeshBuilder):
    for i in range(17):
        var x=Float32(i)-8
        block(m,x,.68,-9.4,.99,1.35,.44,STONE)
        block(m,x,1.43,-9.4,.53,.33,.52,0xffcabb9c)
    for side in range(2):
        var x=Float32(2*side-1)*8.4
        for i in range(11):
            var z=Float32(i)-9
            block(m,x,.57,z,.48,1.14,.99,STONE)
            block(m,x,1.22,z,.56,.27,.49,0xffcabb9c)
        block(m,x,1,-9.4,1.03,2,1.04,STONE)
        roof(m,x,2,-9.4,.78,.74,.62,2)

def surface_cell(c: UInt32) -> Int:
    if c==CREAM or c==0xffe8d2ad: return 1
    if c==STONE or c==0xff8e958d or c==0xffcabb9c or c==0xffa57962: return 2
    if c==0xffa64d37 or c==0xffad553e: return 3
    if c==TILE or c==TILE+0x00070807 or c==0xff414f65 or c==0xff48576c: return 4
    if c==0xff78543a or c==0xff946b46: return 5
    if c==TIMBER or c==RED or c==0xffab7950 or c==0xffac7950 or c==0xffb98b60 or c==0xffb38b63 or c==0xffa57e56: return 0
    return 6

def project_surface(p: Vec3,n: Vec3,center: Vec3,cell: Int) -> Vec3:
    var pu=p.x
    var pv=p.y
    var cu=center.x
    var cv=center.y
    if cell==3 or cell==4 or (abs(n.y)>abs(n.x) and abs(n.y)>abs(n.z)):
        pv=p.z
        cv=center.z
    elif abs(n.x)>abs(n.z):
        pu=p.z
        cu=center.z
    var density=Float32(.56) if cell==3 or cell==4 else Float32(.86)
    # Each atlas cell tiles twice. Integer tile anchors keep neighboring faces continuous.
    var u=min(Float32(.997),max(Float32(.003),.5+(pu*density-floor(cu*density)-.5)*.5))
    var v=min(Float32(.997),max(Float32(.003),.5+(-pv*density-floor(-cv*density)-.5)*.5))
    return Vec3((Float32(cell%4)+u)*.25,(Float32(cell//4)+v)*.5,0)

def weathered(src: MeshBuilder) -> NativeMesh:
    var out_mesh=MeshBuilder()
    for tri in range(0,len(src.mesh.indices),3):
        var first=src.mesh.indices[tri]
        var c=UInt32(0xff000000)|(UInt32(src.mesh.colors[first*4])<<16)|(UInt32(src.mesh.colors[first*4+1])<<8)|UInt32(src.mesh.colors[first*4+2])
        var cell=surface_cell(c)
        var a=src.vertex_pos(first)
        var b=src.vertex_pos(src.mesh.indices[tri+1])
        var d=src.vertex_pos(src.mesh.indices[tri+2])
        var center=(a+b+d)*(Float32(1)/3)
        var normal=(b-a).cross(d-a).normalized()
        var tint=UInt32(0xffededdf) if cell<6 else c
        if cell==0:
            tint=UInt32(0xffa48a74) if c==TIMBER else (UInt32(0xffbc7865) if c==RED else UInt32(0xffe5d7bf))
        if cell==4 and c!=TILE and c!=TILE+0x00070807: tint=0xffc1c7cc
        var start=out_mesh.mesh.vertex_count()
        for i in range(3):
            var j=src.mesh.indices[tri+i]
            var p=src.vertex_pos(j)
            var uv=project_surface(p,normal,center,cell)
            _=out_mesh.add_vertex(p,src.vertex_norm(j),uv.x,uv.y,tint)
        out_mesh.add_tri(start,start+1,start+2)
    return out_mesh^.finish()
