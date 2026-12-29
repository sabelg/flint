"""Parametric completion of the bamboo fishing raft. Coordinates are metres, Y up, bow at -Z."""
from std.math import cos, sin
from flint.assets.glb_writer import write_native_glb
from flint.assets.image import decode_png
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeModel, NativeNode, NativeTexture
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.procedural.part_mating import MatingContract, check_assembly_mating

comptime TAU = Float32(6.28318530718)
comptime ART = "examples/sketches/jiuzhai_raft/"
comptime WHITE = UInt32(0xffffffff)

def part(mut boat: NativeModel, var builder: MeshBuilder, name: String, tile: Int):
    var m = builder^.finish()
    m.name = name
    m.texture = 0
    m.roughness = .83
    for i in range(m.vertex_count()):
        m.texcoords[2*i] = (Float32(tile%3) + .009 + .982*m.texcoords[2*i])/3
        m.texcoords[2*i+1] = (Float32(tile//3) + .009 + .982*m.texcoords[2*i+1])/3
    var n = NativeNode()
    n.name = name
    n.mesh = len(boat.meshes)
    n.mesh_indices.append(n.mesh)
    boat.roots.append(len(boat.nodes))
    boat.nodes.append(n^)
    boat.meshes.append(m^)

def cane(mut m: MeshBuilder, a: Vec3, b: Vec3, r: Float32, end: Float32 = -1, color: UInt32=WHITE):
    m.add_cylinder(a,b,r,r if end<0 else end,segments=10,color=color)

def hoop(mut m: MeshBuilder, center: Vec3, rx: Float32, ry: Float32, rz: Float32, r: Float32, arc: Float32=1):
    var prev = center+Vec3(rx,0,0)
    for i in range(1,41):
        var ang = TAU*Float32(i)/40*arc
        var p = center+Vec3(rx*cos(ang),ry*sin(ang),rz*sin(ang))
        cane(m,prev,p,r)
        prev=p

def lashing_turn(mut cords: MeshBuilder, center: Vec3):
    # Three ply ridges rotate around the rope as it crosses the spar.
    comptime STEPS = 96
    comptime SIDES = 12
    var base = cords.mesh.vertex_count()
    for i in range(STEPS+1):
        var t = Float32(i)/STEPS
        var angle = TAU*t
        var radial = Vec3(0, .071*cos(angle), .114*sin(angle)).normalized()
        var path = center + Vec3(.009*t, .114*cos(angle), .071*sin(angle))
        for j in range(SIDES+1):
            var v = Float32(j)/SIDES
            var phase = TAU*(3*v - 12*t)
            var radius = .0050 + .00085*cos(phase)
            var normal = Vec3(cos(TAU*v), 0, 0) + radial*sin(TAU*v)
            _ = cords.add_vertex(path + normal*radius, normal, v, t,
                color=UInt32(0xffe9d8b8 if cos(phase) > 0 else 0xffc3ae90))
    for i in range(STEPS):
        for j in range(SIDES):
            var k = base+i*(SIDES+1)+j
            cords.add_quad(k,k+1,k+SIDES+2,k+SIDES+1)


def woven_course(mut creel: MeshBuilder, center: Vec3, radius: Float32, row: Int):
    # Every course alternates sides of the thirty upright stakes.
    comptime STEPS = 120
    comptime SIDES = 6
    var base = creel.mesh.vertex_count()
    for i in range(STEPS+1):
        var t = Float32(i)/STEPS
        var a = TAU*t
        var side = Vec3(cos(a), 0, sin(a))
        var wave = .011*cos(15*a + TAU*.5*Float32(row))
        var path = center + Vec3((radius+wave)*cos(a),0,(.89*radius+wave)*sin(a))
        for j in range(SIDES+1):
            var b = Float32(j)*TAU/SIDES
            var normal = side*cos(b) + Vec3(0,sin(b),0)
            _ = creel.add_vertex(path+side*(.0035*cos(b))+Vec3(0,.0070*sin(b),0),
                                 normal, t, Float32(j)/SIDES)
    for i in range(STEPS):
        for j in range(SIDES):
            var k = base+i*(SIDES+1)+j
            creel.add_quad(k,k+1,k+SIDES+2,k+SIDES+1)


def hull(mut boat: NativeModel):
    var bamboo=MeshBuilder()
    var cords=MeshBuilder()
    for i in range(9):
        var x=(Float32(i)-4)*.136
        var radius=.067+.004*sin(Float32(i)*2.4)
        var bow=Float32(-2.82)+.17*abs(x)+.045*sin(Float32(i)*2.85)
        var stern=Float32(2.71)-.12*abs(x)+.064*cos(Float32(i)*4.51)
        bamboo.add_cylinder(Vec3(x,.095,bow),Vec3(x,.095,stern),radius,radius*1.05,segments=20)
        for j in range(11):
            var z=bow+.26+Float32(j)*.49+.035*sin(Float32(i*3+j))
            cane(bamboo,Vec3(x,.095,z),Vec3(x,.095,z+.013),radius*1.07,color=0xffb4ad92)
        for side in range(2):
            var z=bow-.002 if side==0 else stern+.002
            cane(bamboo,Vec3(x,.095,z),Vec3(x,.095,z+.001),radius*.75,color=0xff64513b)
    for j in range(5):
        var z=Float32(-2.20)+Float32(j)*1.10
        cane(bamboo,Vec3(-.68,.194,z),Vec3(.68,.194,z),.048)
        for sign in range(2):
            var x=Float32(2*sign-1)*.49
            for h in range(4):
                var at=x+.009*Float32(h)
                lashing_turn(cords,Vec3(at,.135,z))
    cane(bamboo,Vec3(-.60,.218,-2.67),Vec3(-.60,.218,2.65),.031)
    part(boat,bamboo^,"Nine bamboo floats, nodes and transverse spars",0)
    part(boat,cords^,"Lashings",7)
    var seat=MeshBuilder()
    for sign in range(2):
        var x=Float32(2*sign-1)*.31
        cane(seat,Vec3(x,.166,-.47),Vec3(x,.345,-.47),.042)
        cane(seat,Vec3(x,.166,.18),Vec3(x,.345,.18),.042)
    for i in range(12):
        var x=(Float32(i)-5.5)*.069
        cane(seat,Vec3(x,.35,-.53),Vec3(x,.35,.23),.038)
    part(boat,seat^,"Bamboo seat",1)
    var ribs=MeshBuilder()
    for i in range(3):
        hoop(ribs,Vec3(0,.195,.58+Float32(i)*.66),.56,.47,0,.016,.5)
    cane(ribs,Vec3(0,.66,.52),Vec3(0,.66,1.99),.012)
    cane(ribs,Vec3(-.56,.235,.51),Vec3(-.56,.235,2.02),.048)
    part(boat,ribs^,"Bent canopy hoops and rolled mat",7)
    var awning=MeshBuilder(double_sided=True)
    for j in range(25):
        var w=Float32(j)/24
        for i in range(49):
            var a=TAU*.5*Float32(i)/48
            var radius=.574+.003*sin(Float32(i*13+j))
            var point=Vec3(radius*cos(a),.193+.489*sin(a),.53+1.45*w)
            _=awning.add_vertex(point,Vec3(cos(a),sin(a),0),Float32(i)/48,w)
    for j in range(24):
        for i in range(48):
            var k=j*49+i
            awning.add_quad(k,k+1,k+50,k+49)
    part(boat,awning^,"Deployed reed rain mat",3)
    var creel=MeshBuilder()
    var c=Vec3(.02,.260,1.23)
    for side in range(2):
        var xx=Float32(2*side-1)*.109
        cane(creel,c+Vec3(xx,-.009,-.16),c+Vec3(xx,-.009,.16),.012)
    for j in range(13):
        var offset=Float32(j-6)*.027
        var span=.171*cos(offset*5.7)
        cane(creel,c+Vec3(offset,0,-span),c+Vec3(offset,0,span),.006)
    for i in range(30):
        var a=TAU*Float32(i)/30
        var prev=c+Vec3(.21*cos(a),0,.19*sin(a))
        for j in range(1,12):
            var v=Float32(j)/11
            var radius=.21+.124*sin(v*TAU*.56)-.059*v
            var p=c+Vec3(radius*cos(a),v*.354,radius*.89*sin(a))
            cane(creel,prev,p,.008)
            prev=p
    for i in range(17):
        var v=Float32(i)/16
        var r=.21+.124*sin(v*TAU*.56)-.059*v
        if i == 16:
            hoop(creel,c+Vec3(0,.354*v,0),r,0,r*.89,.014)
        else:
            woven_course(creel,c+Vec3(0,.354*v,0),r,i)
    part(boat,creel^,"Open-work fish creel",3)

def mantle(mut m: MeshBuilder, center: Vec3, r0: Float32, r1: Float32, height: Float32, squash: Float32, seed: Int):
    var start=m.mesh.vertex_count()
    comptime N=108
    for j in range(5):
        var v=Float32(j)/4
        for i in range(N+1):
            var a=TAU*Float32(i)/N
            var fluting=.009*cos(a*38+Float32(seed))+.006*sin(a*13-v)
            var rad=(r0+(r1-r0)*v)+fluting*v
            var fringe=.018*(.7*sin(a*31+Float32(seed))+.3*sin(a*47))*v*v
            var p=center+Vec3(rad*cos(a),-height*v+fringe,rad*squash*sin(a))
            _=m.add_vertex(p,Vec3(cos(a),.48,sin(a)/squash),Float32(i)/N,v)
    for j in range(4):
        for i in range(N):
            var k=start+j*(N+1)+i
            m.add_quad(k,k+1,k+N+2,k+N+1)

def fisher(mut boat: NativeModel):
    var cotton=MeshBuilder()
    cotton.add_ellipsoid(Vec3(0,.64,-.13),Vec3(.286,.33,.245))
    for side in range(2):
        var s=Float32(side*2-1)
        cotton.add_ellipsoid(Vec3(.167*s,.47,-.34),Vec3(.144,.146,.241))
        cane(cotton,Vec3(.241*s,.98,-.15),Vec3(.328*s,.72,-.24),.096,.081)
        cane(cotton,Vec3(.328*s,.72,-.24),Vec3(.21*s,.69,-.43),.081,.054)
    cotton.add_ellipsoid(Vec3(0,1.18,-.16),Vec3(.137,.147,.14))
    part(boat,cotton^,"Indigo clothing",4)
    var face=MeshBuilder()
    face.add_ellipsoid(Vec3(0,1.30,-.16),Vec3(.101,.144,.104))
    face.add_ellipsoid(Vec3(0,1.294,-.259),Vec3(.025,.035,.022))
    for side in range(2):
        face.add_ellipsoid(Vec3(Float32(2*side-1)*.196,.687,-.445),Vec3(.045,.046,.073))
    part(boat,face^,"Fisher face and hands",8)
    var eyes=MeshBuilder()
    for side in range(2):
        var x=Float32(side*2-1)*.042
        eyes.add_ellipsoid(Vec3(x,1.327,-.249),Vec3(.016,.004,.006))
        cane(eyes,Vec3(x-.016,1.344,-.244),Vec3(x+.015,1.348,-.244),.004)
    part(boat,eyes^,"Fisher eyes and brows",5)
    var cape=MeshBuilder(double_sided=True)
    var strands=MeshBuilder()
    for j in range(5):
        var f=Float32(j)
        var y=Float32(1.17)-.102*f
        var hi=Float32(.133)+.043*f
        var lo=Float32(.24)+.022*f
        mantle(cape,Vec3(0,y,-.135),hi,lo,.14,.86,j)
        for i in range(175):
            var a=TAU*Float32(i)/175
            var q=Vec3(cos(a),0,.86*sin(a))
            var center=Vec3(0,y,-.135)
            cane(strands,center+q*(lo-.012)+Vec3(0,-.109,0),center+q*(lo+.012)+Vec3(0,-.15-.025*cos(a*49+f),0),.0024,.0007)
    part(boat,cape^,"Five overlapping cape tiers",2)
    part(boat,strands^,"Cut rush fringe",2)
    var hat=MeshBuilder(double_sided=True)
    for j in range(6):
        var f=Float32(j)
        mantle(hat,Vec3(0,1.62-.037*f,-.16),.013+.050*f,.080+.054*f,.056,.97,j+6)
    hoop(hat,Vec3(0,1.379,-.16),.346,0,.335,.010)
    hoop(hat,Vec3(0,1.429,-.16),.093,0,.099,.008)
    for i in range(2):
        var sign=Float32(2*i-1)
        cane(hat,Vec3(sign*.144,1.46,-.16),Vec3(sign*.083,1.255,-.18),.005)
        cane(hat,Vec3(sign*.083,1.255,-.18),Vec3(0,1.185,-.208),.004)
    part(boat,hat^,"Woven conical hat",2)

def tackle(mut boat: NativeModel):
    var lamp=MeshBuilder()
    var origin=Vec3(.38,.153,-1.93)
    var last=origin
    for i in range(1,25):
        var t=Float32(i)/24
        var p=origin+Vec3(-.20*t*t, .76*(1-(1-t)*(1-t))-.098*t*t*t,0)
        cane(lamp,last,p,.014,.012)
        last=p
    var c=last-Vec3(0,.09,0)
    hoop(lamp,c,.063,.093,0,.005)
    cane(lamp,c-Vec3(0,.169,0),c-Vec3(0,.135,0),.063,.071)
    cane(lamp,c-Vec3(0,.022,0),c+Vec3(0,.001,0),.075,.051)
    for i in range(4):
        var a=Float32(i)*TAU/4
        cane(lamp,c+Vec3(.063*cos(a),-.14,.063*sin(a)),c+Vec3(.061*cos(a+.6),-.018,.061*sin(a+.6)),.004)
    part(boat,lamp^,"Oil lantern and hanging crook",6)
    var gear=MeshBuilder()
    cane(gear,Vec3(-.70,.19,.74),Vec3(-.71,.26,-1.61),.020,.015)
    gear.add_ellipsoid(Vec3(-.71,.26,-1.64),Vec3(.066,.018,.196))
    hoop(gear,Vec3(-.28,.20,-.84),.15,0,.17,.008)
    cane(gear,Vec3(-.28,.20,-.70),Vec3(-.28,.20,-.38),.011)
    for i in range(14):
        var a=TAU*Float32(i)/14
        var e=Vec3(.142*cos(a),0,.16*sin(a))
        cane(gear,Vec3(-.28,.20,-.84)+e,Vec3(-.28,.151,-.84)+e*.2,.0024)
    for j in range(1,6):
        var w=Float32(j)/6
        hoop(gear,Vec3(-.28,.147+.053*w,-.84),.15*w,0,.17*w,.0024)
    part(boat,gear^,"Paddle and hand net",7)

def bird(mut boat: NativeModel):
    var b=MeshBuilder()
    var c=Vec3(-.34,.2375,-1.10)
    for i in range(2):
        var x=Float32(2*i-1)*.049
        cane(b,c+Vec3(x,0,.035),c+Vec3(x,.128,0),.012,.016)
        for j in range(3):
            cane(b,c+Vec3(x,.005,.035),c+Vec3(x+.021*Float32(j-1),0,-.041),.005,.002)
    b.add_ellipsoid(c+Vec3(0,.231,0),Vec3(.096,.124,.196))
    for i in range(7):
        var x=Float32(i-3)*.009
        cane(b,c+Vec3(x,.207,.112),c+Vec3(x*1.5,.104,.354-.003*abs(Float32(i-3))),.023,.006)
    for i in range(2):
        b.add_ellipsoid(c+Vec3(.068*Float32(2*i-1),.242,.022),Vec3(.036,.089,.171))
    var prev=c+Vec3(0,.278,-.085)
    for i in range(1,18):
        var t=Float32(i)/17
        var next=c+Vec3(-.037*t,.278+.237*t,-.085-.072*t-.047*sin(t*TAU))
        cane(b,prev,next,.057-.027*t,.055-.027*t)
        prev=next
    b.add_ellipsoid(prev+Vec3(-.004,.016,-.018),Vec3(.043,.042,.062))
    part(boat,b^,"Cormorant body, folded wings and feet",5)
    var bill=MeshBuilder()
    cane(bill,prev+Vec3(-.012,.010,-.064),prev+Vec3(-.018,.003,-.155),.017,.004)
    cane(bill,prev+Vec3(-.018,.003,-.155),prev+Vec3(-.018,-.008,-.157),.004,.001)
    for i in range(2):
        bill.add_ellipsoid(prev+Vec3(Float32(i*2-1)*.035,.025,-.043),Vec3(.006,.006,.006))
    part(boat,bill^,"Cormorant bill and eyes",6)

def main() raises:
    var boat=NativeModel()
    var img=decode_png(read_bytes(ART+"craft-atlas.png"))
    if img.width==0:
        raise Error("Missing craft atlas")
    var tex=NativeTexture()
    tex.width=img.width
    tex.height=img.height
    tex.pixels=img.pixels.copy()
    boat.textures.append(tex^)
    hull(boat)
    fisher(boat)
    tackle(boat)
    bird(boat)
    var names=List[String]()
    for mesh in boat.meshes:
        names.append(mesh.name.copy())
    # The textile tiers and shelter are open at their hems. Check the two
    # weight-bearing contacts against the generated surfaces and the total size.
    var fits=List[MatingContract]()
    fits.append(MatingContract.flush("Nine bamboo floats, nodes and transverse spars",
                                    "Cormorant body, folded wings and feet", .018))
    fits.append(MatingContract.flush("Nine bamboo floats, nodes and transverse spars",
                                    "Open-work fish creel", .021))
    var report=check_assembly_mating(boat.meshes, names, fits, require_watertight=False, max_allowed_extent_m=5.8)
    print(report.to_json(compact=False))
    if not report.passed:
        raise Error("Raft size or contact check failed")
    if not write_native_glb(ART+"craft.glb",boat):
        raise Error("Could not export raft model")
