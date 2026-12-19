"""Nursery Works 07 and the field surveyor. Meshes use metres, front along +Z."""
from std.math import cos, min, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Quat, Vec3
from flint.sketch.stage import Stage3D, StageMaterial
from craft import PI, block, fern, quad, rod

comptime CREAM = UInt32(0xffcabfa6)
comptime EDGE = UInt32(0xffa39c88)
comptime PETROL = UInt32(0xff374d45)
comptime RUBBER = UInt32(0xff272928)
comptime GRAPHITE = UInt32(0xff48504d)
comptime STEEL = UInt32(0xffb5b6a7)
comptime BRONZE = UInt32(0xffa17b50)
comptime COPPER = UInt32(0xffa76748)
comptime BOLT = UInt32(0xff7d817b)

def oval(mut m: MeshBuilder,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,c: UInt32):
    m.add_ellipsoid(Vec3(x,y,z),Vec3(w,h,d),rings=8,segments=18,color=c)

def cylinder(mut m: MeshBuilder,a: Vec3,b: Vec3,r: Float32,c: UInt32,sides: Int=18):
    m.add_cylinder(a,b,r,r,segments=sides,color=c)

def rail(mut m: MeshBuilder,a: Vec3,b: Vec3,c: Vec3,r: Float32,color: UInt32):
    # Formed copper and rubber hoses use a single quadratic centreline.
    var previous=a
    for i in range(1,13):
        var t=Float32(i)/12
        var p=a*((1-t)*(1-t))+b*(2*t*(1-t))+c*(t*t)
        m.add_cylinder(previous,p,r,r,segments=8,color=color,caps=False)
        previous=p

def casing(mut m: MeshBuilder,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,d: Float32,rad: Float32,bevel: Float32,color: UInt32):
    # Unroll the folded sheet at a fixed texel density. Duplicate the seam so
    # mip filtering never stretches almost the whole texture over the final flat.
    var base=m.mesh.vertex_count()
    var radius=min(rad,min(w,d)*.5)
    var shoulder=min(bevel,min(radius,h*.5))
    var flat_x=w-2*radius
    var flat_z=d-2*radius
    var arc=radius*PI*.5
    for ring in range(4):
        var lip=shoulder if ring==0 or ring==3 else Float32(0)
        var py=y+(-h*.5 if ring==0 else (-h*.5+shoulder if ring==1 else (h*.5-shoulder if ring==2 else h*.5)))
        for j in range(25):
            var corner=(j%24)//6
            var step=(j%24)%6
            var sx:Float32=1 if corner==0 or corner==3 else -1
            var sz:Float32=1 if corner<2 else -1
            var angle=Float32(corner)*PI*.5+Float32(step)*PI*.10
            var nx=cos(angle)
            var nz=sin(angle)
            var px=sx*flat_x*.5+nx*(radius-lip)
            var pz=sz*flat_z*.5+nz*(radius-lip)
            var ny=Float32(-1 if ring==0 else (1 if ring==3 else 0))
            var u=arc*(Float32(j//6)+Float32(step)*.20)+flat_x*Float32((j//6+1)//2)+flat_z*Float32((j//6)//2)
            _=m.add_vertex(Vec3(x+px,py,z+pz),Vec3(nx,ny,nz).normalized(),u,py-y+h*.5,color)
    for ring in range(3):
        for j in range(24):
            var a=base+ring*25+j
            m.add_quad(a,a+25,a+26,a+1)
    for side in range(2):
        var ny=Float32(2*side-1)
        var center=m.add_vertex(Vec3(x,y+ny*h*.5,z),Vec3(0,ny,0),.5,.5,color)
        var start=m.mesh.vertex_count()
        for j in range(24):
            var p=m.vertex_pos(base+side*75+j)
            _=m.add_vertex(p,Vec3(0,ny,0),p.x-x+.5,p.z-z+.5,color)
        for j in range(24):
            var k=(j+1)%24
            if side==0: m.add_tri(center,start+j,start+k)
            else: m.add_tri(center,start+k,start+j)

def bogie(mut m: MeshBuilder,side: Float32,fore: Float32):
    var hip=Vec3(side*.53,.68,fore*.30)
    var knee=Vec3(side*.78,.44,fore*.47)
    var foot=Vec3(side*.80,.17,fore*.60)
    cylinder(m,hip,knee,.098,RUBBER)
    m.add_cylinder(hip,knee,.10,.062,segments=14,color=CREAM)
    cylinder(m,knee,foot,.08,GRAPHITE)
    var a=Vec3(side*.72,.16,fore*.60)
    var b=Vec3(side*.89,.16,fore*.60)
    cylinder(m,a,b,.146,RUBBER,28)
    for i in range(20):
        var angle=Float32(i)*PI/10
        var p=Vec3(side*.807,.16+.144*cos(angle),fore*.60+.144*sin(angle))
        m.add_beveled_box(p,Vec3(.088,.013,.016),bevel=.006,rot=Quat.from_axis_angle(Vec3(1,0,0),angle),color=0xff343633)
    casing(m,side*.815,.246,fore*.60,.245,.078,.36,.047,.014,PETROL)

def keeper(mut m: MeshBuilder,mut eye: MeshBuilder,mut greens: MeshBuilder):
    # A low cast chassis below a floating ivory electronics case.
    for j in range(4):
        bogie(m,Float32(2*(j%2)-1),Float32(2*(j//2)-1))
    casing(m,0,.506,0,1.19,.20,.87,.12,.035,RUBBER)
    casing(m,0,.708,-.01,1.33,.29,1.01,.15,.045,GRAPHITE)
    casing(m,0,.88,0,1.32,.13,.99,.12,.026,PETROL)
    casing(m,0,.989,.018,1.20,.143,.97,.116,.025,CREAM)
    casing(m,0,.985,.492,1.01,.103,.057,.022,.007,RUBBER)
    for j in range(13):
        var x=Float32(j-6)*.069
        block(m,x,.987,.526,.033,.059,.016,UInt32(0xff65645b if j%4 else 0xffa77d49))
    casing(m,.025,1.167,-.08,.50,.20,.57,.072,.028,RUBBER)
    casing(m,.025,1.31,-.07,1.00,.23,.79,.102,.035,EDGE)
    casing(m,.025,1.41,-.06,1.04,.153,.81,.115,.039,CREAM)
    block(m,-.12,1.33,.344,.46,.145,.066,GRAPHITE)
    # Recessed optical barrel and field lamp, with a small reflection on the glass.
    var p=Vec3(-.18,1.335,.372)
    cylinder(m,p,p+Vec3(0,0,.054),.075,RUBBER,28)
    cylinder(m,p+Vec3(0,0,.054),p+Vec3(0,0,.066),.057,0xff435c64,24)
    oval(eye,-.20,1.356,.438,.012,.008,.004,0xffffffff)
    block(m,.038,1.34,.389,.104,.035,.018,0xff414c4a)
    block(eye,.038,1.34,.403,.080,.019,.006,0xffffffff)
    casing(m,-.51,1.24,.04,.12,.32,.36,.05,.018,PETROL)
    # The stem lamp signals the keeper from between the plants.
    cylinder(m,Vec3(-.49,1.411,-.26),Vec3(-.49,1.68,-.26),.025,RUBBER)
    casing(m,-.49,1.70,-.26,.125,.10,.12,.028,.012,0xff97784b)
    block(eye,-.49,1.70,-.20,.082,.055,.01,0xffffd392)
    casing(m,0,1.00,-.53,.66,.31,.28,.062,.022,0xffa36a4f)
    fern(greens,0,1.14,-.53,.47,5)

def keeper_hardware(mut m: MeshBuilder):
    for j in range(4):
        var s=Float32(2*(j%2)-1)
        var f=Float32(2*(j//2)-1)
        var knee=Vec3(s*.78,.44,f*.47)
        cylinder(m,knee+Vec3(-.080,0,0),knee+Vec3(.080,0,0),.106,GRAPHITE)
        cylinder(m,knee+Vec3(s*.080,0,0),knee+Vec3(s*.099,0,0),.060,BRONZE)
        cylinder(m,knee+Vec3(s*.099,0,0),knee+Vec3(s*.116,0,0),.029,STEEL,6)
        var axle=Vec3(s*.891,.16,f*.60)
        cylinder(m,axle,axle+Vec3(s*.027,0,0),.100,BOLT,20)
        cylinder(m,axle+Vec3(s*.028,0,0),axle+Vec3(s*.042,0,0),.052,GRAPHITE,8)
        var guide=Vec3(s*.48,.63,f*.47)
        var seal=Vec3(s*.66,.44,f*.59)
        cylinder(m,guide,seal,.041,BRONZE)
        cylinder(m,seal,Vec3(s*.75,.29,f*.65),.024,STEEL)
        rail(m,Vec3(s*.64,.79,f*.29),Vec3(s*.94,.79,f*.39),knee,.018,COPPER)
        # Case quarter-turn fasteners and side handles.
        var x=s*.395+.025
        var z=f*.270-.06
        cylinder(m,Vec3(x,1.483,z),Vec3(x,1.495,z),.026,BOLT,10)
        block(m,x,1.498,z,.032,.006,.006,0xff43433c)
    for i in range(5):
        block(m,.27,1.493,-.19+.071*Float32(i),.26,.011,.019,GRAPHITE)
    for i in range(2):
        var s=Float32(2*i-1)
        var start=Vec3(s*.64,.79,-.28)
        var end=Vec3(s*.64,.79,.235)
        rail(m,start,start+Vec3(s*.080,.03,.02),start+Vec3(s*.082,.03,.085),.022,STEEL)
        cylinder(m,start+Vec3(s*.082,.03,.085),end+Vec3(s*.082,.03,-.085),.022,STEEL,10)
        rail(m,end+Vec3(s*.082,.03,-.085),end+Vec3(s*.080,.03,-.02),end,.022,STEEL)
    # Left pump with a mechanically graduated pressure gauge, feed and return lines.
    var pump=Vec3(.52,.98,.20)
    cylinder(m,pump,pump+Vec3(.142,0,0),.119,BRONZE)
    cylinder(m,pump+Vec3(.14,0,0),pump+Vec3(.155,0,0),.104,GRAPHITE,24)
    rail(m,Vec3(.45,1.035,-.11),Vec3(.78,1.25,-.12),Vec3(.645,1.013,.12),.021,COPPER)
    rail(m,Vec3(.65,.94,.23),Vec3(.77,.72,.29),Vec3(.52,.72,.40),.023,BRONZE)
    # The lid badge is set into a small stamped mounting frame.
    casing(m,-.12,1.489,-.035,.507,.014,.150,.012,.003,BRONZE)
    cylinder(m,Vec3(-.18,1.335,.372),Vec3(-.18,1.335,.383),.087,BRONZE,28)

def decal(mut m: MeshBuilder,center: Vec3,right: Vec3,up: Vec3,u0: Float32,v0: Float32,u1: Float32,v1: Float32):
    var normal=right.cross(up).normalized()
    # The sketch camera projects local +X to screen left when looking onto +Z.
    var i=m.add_vertex(center-right-up,normal,u1,v1)
    _=m.add_vertex(center+right-up,normal,u0,v1)
    _=m.add_vertex(center+right+up,normal,u0,v0)
    _=m.add_vertex(center-right+up,normal,u1,v0)
    m.add_quad(i,i+1,i+2,i+3)

def keeper_labels(mut m: MeshBuilder):
    decal(m,Vec3(-.120,1.498,-.035),Vec3(.244,0,0),Vec3(0,0,-.064),.003,.003,.996,.247)
    decal(m,Vec3(0,.710,.497),Vec3(.492,0,0),Vec3(0,.112,0),.003,.771,.996,.990)
    # A disc, rather than a square, sits inside the pressure gauge's bezel.
    var p=Vec3(.676,.98,.20)
    var center=m.add_vertex(p,Vec3(1,0,0),.25,.508)
    var start=m.mesh.vertex_count()
    for i in range(32):
        var a=Float32(i)*PI/16
        _=m.add_vertex(p+Vec3(0,.092*sin(a),-.092*cos(a)),Vec3(1,0,0),.25-.220*cos(a),.508-.220*sin(a))
    for i in range(32): m.add_tri(center,start+i,start+(i+1)%32)
    decal(m,Vec3(.004,.993,-.676),Vec3(-.228,0,0),Vec3(0,.103,0),.519,.270,.985,.754)

comptime OCHRE = UInt32(0xffac7043)
comptime WAX = UInt32(0xffbd8454)
comptime HEM = UInt32(0xff866044)
comptime LEATHER = UInt32(0xff685447)
comptime TROUSER = UInt32(0xff48504a)

def coat(mut m: MeshBuilder):
    # Closed back yoke, nipped belted waist and an irregular vented travelling hem.
    var start=m.mesh.vertex_count()
    var ys: List[Float32] = [.57,.606,.735,.92,1.055,1.208,1.345,1.379]
    var widths: List[Float32] = [.268,.276,.253,.214,.178,.220,.257,.187]
    var depths: List[Float32] = [.189,.191,.174,.155,.145,.160,.143,.128]
    for r in range(len(ys)):
        for i in range(33):
            var a=Float32(i)*PI/16
            var wrinkled=cos(9*a+Float32(r)*.43)*Float32(.018 if r<3 else .005)
            var x=(widths[r]+wrinkled)*cos(a)
            var z=(depths[r]+wrinkled)*sin(a)
            var hem=Float32(.020)*sin(3*a)+.016*cos(7*a) if r<2 else Float32(0)
            var normal=Vec3(cos(a),.05,sin(a)).normalized()
            var color=OCHRE if r>0 else HEM
            if r==6 or r==7: color=WAX
            _=m.add_vertex(Vec3(x,ys[r]+hem,z),normal,Float32(i)/32,Float32(r)/7,color)
    for r in range(len(ys)-1):
        for i in range(32):
            var k=start+r*33+i
            m.add_quad(k,k+1,k+34,k+33)
    # A cloth yoke closes the shoulders around the neck at steep camera angles.
    var cap=m.add_vertex(Vec3(0,1.376,0),Vec3(0,1,0),.5,.5,WAX)
    for i in range(32): m.add_tri(cap,start+7*33+i,start+7*33+i+1)
    # Leather cross-body strap from right shoulder to satchel.
    rail(m,Vec3(.163,1.365,-.080),Vec3(.04,1.20,-.23),Vec3(-.163,1.01,-.159),.026,LEATHER)
    rail(m,Vec3(.16,1.37,.050),Vec3(.03,1.20,.23),Vec3(-.158,.988,.145),.026,LEATHER)
    for i in range(5):
        var y=.80+.108*Float32(i)
        var z=Float32(.177 if i<2 else .157)
        cylinder(m,Vec3(.025,y,z),Vec3(.025,y,z+.014),.015,BRONZE,8)
    quad(m,Vec3(-.183,1.207,-.119),Vec3(.183,1.207,-.119),Vec3(.132,1.277,-.145),Vec3(-.132,1.277,-.145),HEM)
    casing(m,-.196,.970,-.010,.121,.205,.220,.033,.014,LEATHER)
    casing(m,-.200,1.034,-.010,.132,.067,.224,.029,.014,0xff86674f)

def limb_mesh(mut m: MeshBuilder,pair: Int,s: Float32):
    # Origin at the anatomical pivot. Flexion is about X in gait.mojo.
    if pair==0:
        m.add_cylinder(Vec3(0,-.386,0),Vec3(0,0,0),.087,.110,segments=15,color=TROUSER)
        oval(m,0,-.378,.006,.082,.073,.078,TROUSER)
    elif pair==1:
        var knee=Vec3(0,0,0)
        var ankle=Vec3(0,-.365,0)
        m.add_cylinder(ankle,knee,.066,.080,segments=15,color=TROUSER)
        m.add_cylinder(ankle,ankle+Vec3(0,.145,0),.067,.077,segments=14,color=LEATHER)
        cylinder(m,ankle+Vec3(0,.132,0),ankle+Vec3(0,.147,0),.080,HEM,14)
    elif pair==2:
        casing(m,0,-.116,.036,.155,.059,.274,.051,.010,RUBBER)
        oval(m,0,-.063,.041,.077,.074,.135,LEATHER)
        oval(m,0,-.017,-.012,.069,.077,.069,LEATHER)
    else:
        var shoulder=Vec3(0,0,0)
        var elbow=Vec3(s*.060,-.190,-.022)
        var wrist=Vec3(s*.057,-.365,.065)
        m.add_cylinder(shoulder,elbow,.095,.073,segments=16,color=OCHRE)
        m.add_cylinder(elbow,wrist,.075,.056,segments=16,color=WAX)
        oval(m,0,.001,0,.094,.078,.105,WAX)
        cylinder(m,wrist,wrist+Vec3(0,.040,-.013),.058,HEM,14)
        oval(m,wrist.x,wrist.y-.049,wrist.z+.011,.047,.069,.045,LEATHER)

def surveyor_limbs(mut stage: Stage3D,material: StageMaterial,origin: Vec3) raises:
    var head=stage.load_model("examples/sketches/fern_exchange/surveyor-head.glb")
    if head<0: raise Error("Could not load the surveyor portrait")
    stage.set_pos(head,origin)
    for pair in range(4):
        var name="Surveyor thigh" if pair==0 else ("Surveyor shin" if pair==1 else ("Surveyor boot" if pair==2 else "Surveyor arm"))
        for i in range(2):
            var s=Float32(i*2-1)
            var mesh=MeshBuilder()
            limb_mesh(mesh,pair,s)
            var x=s*(Float32(.211) if pair==3 else Float32(.105))
            var y: Float32=.838
            if pair==1: y=.47
            elif pair==2: y=.146
            elif pair==3: y=1.307
            var z=Float32(.11) if pair==1 else Float32(0)
            _=stage.add(mesh^.finish(),material,pos=origin+Vec3(x,y,z),name=name)

def visitor(mut m: MeshBuilder):
    coat(m)
    # The portrait's neck disappears into the wool scarf.
    oval(m,0,1.38,-.014,.120,.058,.108,HEM)
    oval(m,0,1.405,.007,.089,.043,.085,0xff56524b)
