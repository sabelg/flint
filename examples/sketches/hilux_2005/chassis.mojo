"""Ladder chassis, five-speed 4WD running gear and 255/70 R15 road wheels."""
from std.math import sin, cos, min, max
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import box, sphere, tube
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from flint.render.stage_material import StageMaterial
from chassis_finishes import WheelFinishes

comptime TURN: Float32 = 6.283185307
comptime AXLE: Float32 = 1.5425
comptime HALF_TRACK: Float32 = 0.770
comptime HUB_Y: Float32 = 0.369


def iron() -> StageMaterial:
    return mat_pbr(Vec3(0.095,0.105,0.11),roughness=0.47,metallic=0.70)


def coated() -> StageMaterial:
    return mat_pbr(Vec3(0.050,0.058,0.064),roughness=0.54,metallic=0.52)


def aluminium() -> StageMaterial:
    return mat_pbr(Vec3(0.58,0.61,0.64),roughness=0.28,metallic=0.83)


def rubber() -> StageMaterial:
    return mat_pbr(Vec3(0.034,0.038,0.040),roughness=0.84,metallic=0.025)


def rod(a: Vec3, b: Vec3, r: Float32, end: Float32, segments: Int = 18) -> NativeMesh:
    var mesh = MeshBuilder()
    mesh.add_cylinder(a,b,r,end,segments)
    return mesh^.finish()


def flat(mut m: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3):
    var n = (b-a).cross(c-a).normalized()
    var i=m.add_vertex(a,n,0,0)
    _=m.add_vertex(b,n,1,0)
    _=m.add_vertex(c,n,1,1)
    _=m.add_vertex(d,n,0,1)
    m.add_quad(i,i+1,i+2,i+3)


def profile_x(profile: List[Vec2], segments: Int, sign: Float32 = 1, radial_uv: Bool = False) -> NativeMesh:
    """Radial cross section in (offset along axle, radius) with smooth stations."""
    var m=MeshBuilder()
    var count=len(profile)
    for i in range(count):
        var next=profile[min(count-1,i+1)]
        var prev=profile[max(0,i-1)]
        var dx=next.x-prev.x
        var dr=next.y-prev.y
        for j in range(segments+1):
            var t=TURN*Float32(j)/Float32(segments)
            var p=profile[i]
            var normal=Vec3(-dr*sign,dx*cos(t),dx*sin(t))
            var v = p.y*6 if radial_uv else Float32(i)/Float32(count-1)
            _=m.add_vertex(Vec3(p.x*sign,p.y*cos(t),p.y*sin(t)),normal,Float32(j)/Float32(segments),v)
            if i>0 and j>0:
                var k=i*(segments+1)+j
                m.add_quad(k-segments-2,k-segments-1,k,k-1)
    return m^.finish()


def tyre() -> NativeMesh:
    var p: List[Vec2]=[Vec2(-0.093,0.191),Vec2(-0.105,0.199),Vec2(-0.117,0.237),
        Vec2(-0.127,0.276),Vec2(-0.126,0.300),Vec2(-0.120,0.327),Vec2(-0.109,0.348),
        Vec2(-0.091,0.357),Vec2(-0.053,0.361),Vec2(0.053,0.361),Vec2(0.091,0.357),
        Vec2(0.109,0.348),Vec2(0.120,0.327),Vec2(0.126,0.300),Vec2(0.127,0.276),
        Vec2(0.117,0.237),Vec2(0.105,0.199),Vec2(0.093,0.191),Vec2(-0.093,0.191)]
    return profile_x(p,64)


def tread() -> NativeMesh:
    var m=MeshBuilder()
    for row in range(4):
        var left=Float32(row-2)*0.053+0.002
        var right=left+0.048
        var skew: Float32=0.045 if row<2 else -0.045
        for i in range(40):
            var t=TURN*(Float32(i)+Float32(row%2)*0.5)/40
            var a=Vec3(left,cos(t),sin(t))
            var b=Vec3(right,cos(t+skew),sin(t+skew))
            var c=Vec3(right,cos(t+skew+0.125),sin(t+skew+0.125))
            var d=Vec3(left,cos(t+0.125),sin(t+0.125))
            var ra: Float32=0.359 if row==0 else 0.369
            var rb: Float32=0.359 if row==3 else 0.369
            var pa=Vec3(a.x,a.y*ra,a.z*ra)
            var pb=Vec3(b.x,b.y*rb,b.z*rb)
            var pc=Vec3(c.x,c.y*rb,c.z*rb)
            var pd=Vec3(d.x,d.y*ra,d.z*ra)
            var qa=pa-Vec3(0,a.y,a.z)*0.009
            var qb=pb-Vec3(0,b.y,b.z)*0.009
            var qc=pc-Vec3(0,c.y,c.z)*0.009
            var qd=pd-Vec3(0,d.y,d.z)*0.009
            flat(m,pa,pd,pc,pb)
            flat(m,pa,pb,qb,qa)
            flat(m,pb,pc,qc,qb)
            flat(m,pc,pd,qd,qc)
            flat(m,pd,pa,qa,qd)
    return m^.finish()


def rim_shell(sign: Float32) -> NativeMesh:
    var p: List[Vec2]=[Vec2(-0.099,0.177),Vec2(-0.099,0.192),Vec2(-0.092,0.197),
        Vec2(-0.084,0.190),Vec2(-0.064,0.185),Vec2(-0.052,0.165),
        Vec2(0.022,0.165),Vec2(0.045,0.184),Vec2(0.078,0.188),
        Vec2(0.097,0.196),Vec2(0.104,0.195),Vec2(0.103,0.184),Vec2(0.090,0.174),
        Vec2(0.055,0.173),Vec2(0.025,0.151),Vec2(-0.057,0.151),Vec2(-0.077,0.173),Vec2(-0.099,0.177)]
    return profile_x(p,64,sign,radial_uv=True)


def spoke_point(x: Float32,r: Float32,t: Float32, sign: Float32) -> Vec3:
    return Vec3(sign*x,r*cos(t),r*sin(t))


def rim_face(sign: Float32) -> NativeMesh:
    var m=MeshBuilder()
    m.add_cylinder(Vec3(sign*0.040,0,0),Vec3(sign*0.097,0,0),0.098,0.089,42)
    for i in range(6):
        var t=TURN*Float32(i)/6
        # Sloped facets form a dished six-spoke casting with open ventilation windows.
        var a=spoke_point(0.090,0.078,t-0.31,sign)
        var b=spoke_point(0.090,0.078,t+0.31,sign)
        var c=spoke_point(0.065,0.178,t+0.23,sign)
        var d=spoke_point(0.065,0.178,t-0.23,sign)
        var e=spoke_point(0.103,0.078,t,sign)
        var f=spoke_point(0.088,0.182,t,sign)
        var inset=Vec3(sign*0.023,0,0)
        if sign>0:
            flat(m,a,d,f,e)
            flat(m,e,f,c,b)
        else:
            flat(m,e,f,d,a)
            flat(m,b,c,f,e)
        flat(m,a,a-inset,d-inset,d)
        flat(m,b,c,c-inset,b-inset)
    return m^.finish()


def lug_nuts(sign: Float32) -> NativeMesh:
    var m=MeshBuilder()
    for i in range(6):
        var t=TURN*(Float32(i)+0.5)/6
        var p=Vec3(sign*0.097,0.069*cos(t),0.069*sin(t))
        m.add_cylinder(p,p+Vec3(sign*0.012,0,0),0.014,0.013,6)
    return m^.finish()


def add_wheel(mut s: Stage3D, finishes: WheelFinishes, wheels: Int, tag: String, location: String, side: Float32, z: Float32):
    var wheel=s.group("Wheel "+tag,pos=Vec3(side*HALF_TRACK,HUB_Y,z),parent=wheels)
    _=s.add(tyre(),finishes.casing,parent=wheel,name=location+" tyre casing")
    _=s.add(tread(),finishes.tread,parent=wheel,name=location+" tyre tread")
    _=s.add(rim_shell(side),finishes.rim,parent=wheel,name=location+" alloy rim barrel")
    _=s.add(rim_face(side),finishes.rim,parent=wheel,name=location+" six-spoke wheel centre")
    _=s.add(lug_nuts(side),aluminium(),parent=wheel,name=location+" wheel nuts")
    _=s.add(rod(Vec3(side*0.096,0,0),Vec3(side*0.109,0,0),0.048,0.043,32),
            iron(),parent=wheel,name=location+" centre cap")
    var sidewall: List[Vec2]=[Vec2(0.120,0.241),Vec2(0.123,0.247),Vec2(0.122,0.250)]
    _=s.add(profile_x(sidewall,64,side),rubber(),parent=wheel,name=location+" sidewall bead protector")


def frame_rail(side: Float32) -> NativeMesh:
    var path: List[Vec3]=[Vec3(0.36,0.53,2.23),Vec3(0.36,0.54,1.67),Vec3(0.36,0.51,1.18),
        Vec3(0.41,0.43,0.72),Vec3(0.45,0.41,0.28),Vec3(0.45,0.41,-0.63),
        Vec3(0.43,0.49,-1.06),Vec3(0.42,0.61,-1.42),Vec3(0.42,0.62,-1.71),
        Vec3(0.43,0.55,-2.03),Vec3(0.45,0.52,-2.63)]
    var m=MeshBuilder()
    for i in range(len(path)-1):
        var a=path[i]
        var b=path[i+1]
        a.x*=side
        b.x*=side
        var dx=Vec3(0.045,0,0)
        var dy=Vec3(0,0.079,0)
        flat(m,a+dx+dy,b+dx+dy,b-dx+dy,a-dx+dy)
        flat(m,a-dx-dy,b-dx-dy,b+dx-dy,a+dx-dy)
        flat(m,a+dx-dy,b+dx-dy,b+dx+dy,a+dx+dy)
        flat(m,a-dx+dy,b-dx+dy,b-dx-dy,a-dx-dy)
        if i==0:
            flat(m,a-dx-dy,a+dx-dy,a+dx+dy,a-dx+dy)
        if i==len(path)-2:
            flat(m,b-dx-dy,b-dx+dy,b+dx+dy,b+dx-dy)
    return m^.finish()


def spring_helix(side: Float32) -> NativeMesh:
    var path=List[Vec3]()
    for i in range(75):
        var u=Float32(i)/74
        var angle=u*TURN*5.25
        path.append(Vec3(side*(0.565-0.075*u)+0.063*cos(angle),0.36+0.36*u,AXLE+0.063*sin(angle)))
    return tube(path,radius=0.010,segs=88,sides=6)


def leaf(x: Float32, index: Int) -> NativeMesh:
    var m=MeshBuilder()
    var half=0.616-0.10*Float32(index)
    for j in range(12):
        var a=Float32(j)/6-1
        var b=Float32(j+1)/6-1
        var za=-AXLE+a*half
        var zb=-AXLE+b*half
        var ya=0.283-Float32(index)*0.013+0.115*a*a*half/0.616
        var yb=0.283-Float32(index)*0.013+0.115*b*b*half/0.616
        var left=Vec3(x-0.035,ya,za)
        var right=Vec3(x+0.035,ya,za)
        var left2=Vec3(x-0.035,yb,zb)
        var right2=Vec3(x+0.035,yb,zb)
        var depth=Vec3(0,0.011,0)
        flat(m,left,left2,right2,right)
        flat(m,left-depth,right-depth,right2-depth,left2-depth)
        flat(m,left,left-depth,left2-depth,left2)
        flat(m,right,right2,right2-depth,right-depth)
        if j==0:
            flat(m,left,right,right-depth,left-depth)
        if j==11:
            flat(m,left2,left2-depth,right2-depth,right2)
    return m^.finish()


def arm(side: Float32, upper: Bool) -> NativeMesh:
    var m=MeshBuilder()
    var h: Float32=0.566 if upper else 0.289
    var root=Vec3(side*0.37,h,AXLE)
    var joint=Vec3(side*0.674,h+(Float32(0.015) if upper else Float32(-0.003)),AXLE)
    var length: Float32=0.132 if upper else 0.214
    var r: Float32=0.023 if upper else 0.031
    for i in range(2):
        var origin=root+Vec3(0,0,Float32(i*2-1)*length)
        m.add_cylinder(origin,joint,r,r*0.85,12)
        m.add_cylinder(origin-Vec3(0,0,0.031),origin+Vec3(0,0,0.031),r*1.45,r*1.45,14)
    m.add_ellipsoid(joint,Vec3(r*1.4,r*1.3,r*1.5),8,12)
    return m^.finish()


def add_axle_parts(mut s: Stage3D, suspension: Int, steering: Int, brakes: Int, drive: Int,
                   side: Float32, front: Bool, name: String, finishes: WheelFinishes):
    var z: Float32=AXLE if front else -AXLE
    var center=Vec3(side*0.754,HUB_Y,z)
    var chrome=aluminium()
    var steel=iron()
    var dark=coated()
    if front:
        _=s.add(arm(side,False),dark,parent=suspension,name=name+" lower wishbone")
        _=s.add(arm(side,True),steel,parent=suspension,name=name+" upper wishbone")
        _=s.add(spring_helix(side),dark,parent=suspension,name=name+" coil spring")
        var low=Vec3(side*0.565,0.319,z)
        var mid=Vec3(side*0.517,0.555,z)
        var high=Vec3(side*0.479,0.747,z)
        _=s.add(rod(low,mid,0.028,0.030),steel,parent=suspension,name=name+" shock absorber")
        _=s.add(rod(mid,high,0.013,0.013),chrome,parent=suspension,name=name+" damper rod")
        _=s.add(rod(high-Vec3(0,0.024,0),high,0.077,0.071),steel,parent=suspension,name=name+" upper spring seat")
        _=s.add(rod(Vec3(side*0.682,0.28,z),Vec3(side*0.658,0.60,z),0.034,0.023),
                steel,parent=steering,name=name+" steering knuckle")
        _=s.add(rod(Vec3(side*0.34,0.45,z-0.17),Vec3(side*0.671,0.423,z-0.115),0.014,0.012),
                steel,parent=steering,name=name+" steering tie rod")
        _=s.add(rod(Vec3(side*0.15,0.425,z),center,0.022,0.023),steel,parent=drive,name=name+" CV half shaft")
        for end in range(2):
            var boot=MeshBuilder()
            var base: Float32=0.58 if end else 0.20
            for ring in range(5):
                var a=base+Float32(ring)*0.015
                var r=0.051-Float32(ring)*0.004
                boot.add_cylinder(Vec3(side*a,0.400,z),Vec3(side*(a+0.007),0.400,z),r-0.007,r,16)
                boot.add_cylinder(Vec3(side*(a+0.007),0.400,z),Vec3(side*(a+0.015),0.400,z),r,r-0.009,16)
            var which=String(" outer CV boot") if end else String(" inner CV boot")
            _=s.add(boot^.finish(),rubber(),parent=drive,name=name+which)
        # 297 mm rotor, vent slots between two swept faces.
        var blank: List[Vec2]=[Vec2(-0.0125,0.071),Vec2(-0.0125,0.1485),Vec2(-0.005,0.1485),
            Vec2(-0.005,0.080),Vec2(0.005,0.080),Vec2(0.005,0.1485),Vec2(0.0125,0.1485),
            Vec2(0.0125,0.071),Vec2(-0.0125,0.071)]
        _=s.add(profile_x(blank,48,side,radial_uv=True),finishes.disc,pos=center,parent=brakes,name=name+" ventilated brake disc")
        _=s.add(box(0.090,0.143,0.067,bevel=0.021),steel,pos=center+Vec3(0,0.023,-0.119),
                parent=brakes,name=name+" brake caliper")
        _=s.add(box(0.046,0.106,0.023,bevel=0.005),dark,pos=center+Vec3(0,0.018,-0.100),
                parent=brakes,name=name+" brake pad pair")
    else:
        for n in range(4):
            _=s.add(leaf(side*0.471,n),steel,parent=suspension,name=name+" leaf spring plate "+String(n+1))
        var bracket=MeshBuilder()
        for j in range(2):
            var zz=z+Float32(j*2-1)*0.616
            bracket.add_beveled_box(Vec3(side*0.472,0.46,zz),Vec3(0.047,0.070,0.030),0.008)
            bracket.add_cylinder(Vec3(side*0.418,0.402,zz),Vec3(side*0.523,0.402,zz),0.035,0.035,16)
        _=s.add(bracket^.finish(),dark,parent=suspension,name=name+" leaf spring hangers")
        var clamps=MeshBuilder()
        for j in range(2):
            var zz=z+Float32(j*2-1)*0.055
            clamps.add_beveled_box(Vec3(side*0.471,0.221,zz),Vec3(0.058,0.010,0.015),0.005)
            for k in range(2):
                var xx=side*0.471+Float32(k*2-1)*0.048
                clamps.add_cylinder(Vec3(xx,0.216,zz),Vec3(xx,0.407,zz),0.009,0.009,8)
        _=s.add(clamps^.finish(),chrome,parent=suspension,name=name+" axle U-bolts and clamps")
        var low=Vec3(side*0.51,0.31,z)
        var mid=Vec3(side*0.46,0.50,z+0.12*side)
        var high=Vec3(side*0.40,0.66,z+0.22*side)
        _=s.add(rod(low,mid,0.034,0.034),dark,parent=suspension,name=name+" rear shock absorber")
        _=s.add(rod(mid,high,0.014,0.014),chrome,parent=suspension,name=name+" rear damper rod")
        _=s.add(rod(Vec3(side*0.117,HUB_Y,z),center,0.057,0.048),steel,parent=drive,name=name+" rear axle tube")
        var drum: List[Vec2]=[Vec2(-0.069,0.038),Vec2(-0.069,0.145),Vec2(-0.062,0.153),
            Vec2(0.012,0.153),Vec2(0.023,0.144),Vec2(0.024,0.072),Vec2(0.031,0.065),
            Vec2(0.031,0.038),Vec2(-0.069,0.038)]
        _=s.add(profile_x(drum,48,side),steel,pos=center,parent=brakes,name=name+" brake drum")
        for shoe in range(2):
            var band=MeshBuilder()
            for k in range(13):
                var t0=Float32(shoe)*TURN/2 + 0.12 + 2.84*Float32(k)/13
                var t1=Float32(shoe)*TURN/2 + 0.12 + 2.84*Float32(k+1)/13
                var v0=spoke_point(-0.045,0.147,t0,side)
                var v1=spoke_point(0.0,0.147,t0,side)
                var v2=spoke_point(0.0,0.147,t1,side)
                var v3=spoke_point(-0.045,0.147,t1,side)
                flat(band,v0,v3,v2,v1)
            _=s.add(band^.finish(),rubber(),pos=center,parent=brakes,name=name+" brake shoe "+String(shoe+1))
        _=s.add(rod(center+Vec3(-0.012,0.103,-0.036),center+Vec3(-0.012,0.103,0.036),0.023,0.023),
                dark,parent=brakes,name=name+" brake wheel cylinder")
    _=s.add(rod(center-Vec3(side*0.067,0,0),center+Vec3(side*0.042,0,0),0.066,0.062),
            steel,parent=drive,name=name+" wheel bearing hub")
    var line: List[Vec3]=[center+Vec3(-0.10*side,0.05,-0.095),center+Vec3(-0.14*side,0.14,-0.07),
        center+Vec3(-0.21*side,0.19,0.06),Vec3(side*0.39,0.52,z+0.14)]
    _=s.add(tube(line,radius=0.007,segs=12,sides=6),rubber(),parent=brakes,name=name+" flexible brake hose")


def add_frame(mut s: Stage3D, group: Int):
    var grey=coated()
    for i in range(2):
        var side=Float32(1-2*i)
        var where=String("Left") if i==0 else String("Right")
        _=s.add(frame_rail(side),grey,parent=group,name=where+" boxed frame rail")
        for j in range(3):
            var z=1.03-Float32(j)*0.93
            _=s.add(box(0.31,0.08,0.15,bevel=0.013),grey,pos=Vec3(0.53*side,0.55,z),parent=group,
                    name=where+" cab mount outrigger "+String(j+1))
    var zs: List[Float32]=[2.14,1.52,0.55,-0.27,-1.08,-2.13,-2.57]
    var ys: List[Float32]=[0.53,0.46,0.45,0.41,0.49,0.55,0.52]
    for i in range(len(zs)):
        _=s.add(box(0.86,0.092,0.10,bevel=0.014),grey,pos=Vec3(0,ys[i],zs[i]),parent=group,
                name="Frame crossmember "+String(i+1))
    _=s.add(box(0.64,0.029,0.69,bevel=0.011),iron(),pos=Vec3(0,0.299,1.54),parent=group,name="Front underguard")
    _=s.add(box(0.41,0.028,0.37,bevel=0.009),iron(),pos=Vec3(0.09,0.285,-0.17),parent=group,name="Transfer case guard")


def helical_gear(radius: Float32, teeth: Int) -> NativeMesh:
    """Visible tooth flanks twist between the two faces of each illustrative gear."""
    var mesh=MeshBuilder()
    for i in range(teeth*4):
        var a=TURN*Float32(i)/Float32(teeth*4)
        var b=TURN*Float32(i+1)/Float32(teeth*4)
        var r0=radius*(Float32(1) if i%4==1 or i%4==2 else Float32(0.91))
        var r1=radius*(Float32(1) if (i+1)%4==1 or (i+1)%4==2 else Float32(0.91))
        var rear0=Vec3(r0*cos(a),r0*sin(a),-0.019)
        var rear1=Vec3(r1*cos(b),r1*sin(b),-0.019)
        var front0=Vec3(r0*cos(a+0.064),r0*sin(a+0.064),0.019)
        var front1=Vec3(r1*cos(b+0.064),r1*sin(b+0.064),0.019)
        flat(mesh,rear0,rear1,front1,front0)
        flat(mesh,front0,front1,Vec3(0.023*cos(b+0.064),0.023*sin(b+0.064),0.019),
             Vec3(0.023*cos(a+0.064),0.023*sin(a+0.064),0.019))
        flat(mesh,rear1,rear0,Vec3(0.023*cos(a),0.023*sin(a),-0.019),Vec3(0.023*cos(b),0.023*sin(b),-0.019))
    return mesh^.finish()


def add_driveline(mut s: Stage3D, drive: Int, steering: Int, suspension: Int, brakes: Int):
    var silver=aluminium()
    var grey=iron()
    var black=coated()
    _=s.add(rod(Vec3(0,0.765,1.058),Vec3(0,0.724,0.792),0.202,0.127,24),silver,parent=drive,name="Clutch bellhousing")
    _=s.add(rod(Vec3(0,0.765,1.003),Vec3(0,0.765,1.026),0.146,0.146,32),grey,parent=drive,name="Clutch friction disc")
    _=s.add(rod(Vec3(0,0.762,0.966),Vec3(0,0.765,1.003),0.164,0.145,32),grey,parent=drive,name="Pressure plate")
    _=s.add(rod(Vec3(0,0.724,0.800),Vec3(0,0.537,0.19),0.146,0.109,24),silver,parent=drive,name="Five-speed gearbox housing")
    for i in range(5):
        var z=0.747-Float32(i)*0.102
        var r=0.102-Float32(i)*0.008
        var h=0.537+(z-0.19)*0.307
        _=s.add(helical_gear(r,32-2*i),grey,pos=Vec3(0,h,z),parent=drive,name="Manual gearbox gear "+String(i+1))
        _=s.add(helical_gear(0.129-r,10+i*2),silver,pos=Vec3(0,h-0.124,z),parent=drive,
                name="Layshaft gear "+String(i+1))
    _=s.add(rod(Vec3(0,0.605,0.79),Vec3(0,0.416,0.195),0.015,0.015),grey,parent=drive,name="Transmission layshaft")
    _=s.add(rod(Vec3(0,0.755,0.938),Vec3(0,0.756,0.958),0.050,0.050),silver,parent=drive,name="Clutch release bearing")
    _=s.add(rod(Vec3(-0.039,0.748,0.946),Vec3(-0.176,0.696,0.902),0.014,0.011),grey,parent=drive,name="Clutch release fork")
    _=s.add(rod(Vec3(0,0.765,1.014),Vec3(0,0.515,0.13),0.022,0.022),grey,parent=drive,name="Transmission mainshaft")
    _=s.add(box(0.35,0.226,0.304,bevel=0.044),silver,pos=Vec3(0.078,0.493,0.045),parent=drive,name="Two-speed transfer case")
    _=s.add(rod(Vec3(0,0.48,-0.103),Vec3(0,HUB_Y,-1.36),0.049,0.049),black,parent=drive,name="Rear propeller shaft")
    _=s.add(rod(Vec3(0.197,0.455,0.15),Vec3(0.167,0.421,1.40),0.041,0.041),black,parent=drive,name="Front propeller shaft")
    for i in range(2):
        var z: Float32=AXLE if i==0 else -AXLE
        var x: Float32=0.113 if i==0 else 0
        var h: Float32=0.424 if i==0 else HUB_Y
        var family=String("Front") if i==0 else String("Rear")
        _=s.add(sphere(1,segs=22),grey,pos=Vec3(x,h,z),scale=Vec3(0.163,0.139,0.168),parent=drive,name=family+" differential carrier")
        var bell=rod(Vec3(x,h,z),Vec3(x,h,z+(Float32(0.216) if i else Float32(-0.216))),0.107,0.059)
        _=s.add(bell,black,parent=drive,name=family+" pinion housing")
        _=s.add(rod(Vec3(x-0.018,h,z),Vec3(x+0.018,h,z),0.106,0.106,36),silver,parent=drive,name=family+" differential crown wheel")
    _=s.add(rod(Vec3(-0.36,0.45,AXLE-0.17),Vec3(0.36,0.45,AXLE-0.17),0.030,0.030),
            grey,parent=steering,name="Rack and pinion housing")
    _=s.add(rod(Vec3(-0.21,0.46,AXLE-0.17),Vec3(-0.34,0.96,0.708),0.015,0.018),
            grey,parent=steering,name="Intermediate steering shaft")
    var anti: List[Vec3]=[Vec3(-0.605,0.46,1.54),Vec3(-0.57,0.45,1.80),Vec3(-0.35,0.44,1.87),
        Vec3(0.35,0.44,1.87),Vec3(0.57,0.45,1.80),Vec3(0.605,0.46,1.54)]
    _=s.add(tube(anti,radius=0.019,segs=20,sides=8),black,parent=suspension,name="Front anti-roll bar")
    _=s.add(box(0.111,0.095,0.083,bevel=0.009),silver,pos=Vec3(-0.54,0.889,1.16),parent=brakes,name="ABS hydraulic modulator")
    _=s.add(rod(Vec3(-0.423,1.018,0.796),Vec3(-0.423,1.018,0.869),0.107,0.110,32),
            black,parent=brakes,name="Vacuum brake booster")
    _=s.add(rod(Vec3(-0.423,1.018,0.867),Vec3(-0.423,1.018,1.00),0.031,0.028),
            silver,parent=brakes,name="Brake master cylinder")
    _=s.add(box(0.075,0.068,0.095,bevel=0.016),mat_pbr(Vec3(0.64,0.63,0.49),roughness=0.58),
            pos=Vec3(-0.423,1.069,0.946),parent=brakes,name="Brake fluid reservoir")
    for i in range(2):
        var side=Float32(1-2*i)
        var which=String("Left") if i==0 else String("Right")
        var parking: List[Vec3]=[Vec3(-0.07,0.66,0.02),Vec3(-0.09,0.471,-0.26),
            Vec3(side*0.30,0.43,-0.77),Vec3(side*0.48,0.39,-1.28),Vec3(side*0.695,0.364,-1.56)]
        _=s.add(tube(parking,radius=0.008,segs=15,sides=6),rubber(),parent=brakes,name=which+" parking brake cable")



def add_chassis(mut stage: Stage3D):
    var finishes = WheelFinishes(stage)
    var frame=stage.group("Frame")
    var suspension=stage.group("Suspension")
    var steering=stage.group("Steering")
    var brakes=stage.group("Brakes")
    var wheels=stage.group("Wheels")
    var drive=stage.group("Driveline")
    add_frame(stage,frame)
    add_driveline(stage,drive,steering,suspension,brakes)
    for axle in range(2):
        var z: Float32=AXLE if axle==0 else -AXLE
        for i in range(2):
            var side=Float32(1-2*i)
            var name=String("Front left") if axle==0 else String("Rear left")
            var tag=String("FL") if axle==0 else String("RL")
            if i==1:
                name=String("Front right") if axle==0 else String("Rear right")
                tag=String("FR") if axle==0 else String("RR")
            add_wheel(stage,finishes,wheels,tag,name,side,z)
            add_axle_parts(stage,suspension,steering,brakes,drive,side,axle==0,name,finishes)
    # Horizontal under-bed spare remains fixed when the road wheels turn.
    var spare=stage.group("Spare wheel",pos=Vec3(0,0.449,-2.132),rot_deg=Vec3(0,0,90),parent=wheels)
    _=stage.add(tyre(),finishes.casing,parent=spare,name="Spare tyre casing")
    _=stage.add(tread(),finishes.tread,parent=spare,name="Spare tyre tread")
    _=stage.add(rim_shell(1),iron(),parent=spare,name="Spare rim barrel")
    _=stage.add(rim_face(1),iron(),parent=spare,name="Spare wheel centre")
    _=stage.add(rod(Vec3(0,0.31,-2.132),Vec3(0,0.65,-2.132),0.014,0.014),iron(),parent=frame,name="Spare wheel carrier spindle")
