"""Castings, cam hardware, vermilion cam covers and twin bell-mouth induction."""
from std.math import sin, cos, sqrt, min, max
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import box, cylinder, extrude, lathe, torus, tube
from flint.procedural.textures import mat_pbr, TexCanvas
from flint.sketch import Stage3D
from parts import Assembly, put

comptime TAU: Float32 = 6.28318530718
comptime TILT_SIN: Float32 = 0.537299608
comptime TILT_COS: Float32 = 0.843391446


def bank_pos(side: Int, height: Float32, across: Float32, z: Float32) -> Vec3:
    # Across increases toward the exhaust port on either bank.
    return Vec3(Float32(side)*(height*TILT_SIN + across*TILT_COS),
                1.24 + height*TILT_COS - across*TILT_SIN, z)


def cam_cover() -> NativeMesh:
    var p = List[Vec2]()
    p.append(Vec2(-0.43,-0.13))
    p.append(Vec2( 0.43,-0.13))
    p.append(Vec2( 0.44,-0.035))
    p.append(Vec2( 0.418,0.070))
    p.append(Vec2( 0.375,0.137))
    p.append(Vec2( 0.297,0.169))
    p.append(Vec2( 0.165,0.169))
    p.append(Vec2( 0.108,0.108))
    p.append(Vec2(-0.108,0.108))
    p.append(Vec2(-0.165,0.169))
    p.append(Vec2(-0.30,0.169))
    p.append(Vec2(-0.378,0.141))
    p.append(Vec2(-0.427,0.075))
    return extrude(p, 3.56, bevel=0.026)


def cam_bosses() -> NativeMesh:
    var mesh = MeshBuilder()
    var zs: List[Float32] = [-1.774,-1.754,-1.70,1.70,1.754,1.774]
    var widths: List[Float32] = [0.175,0.215,0.236,0.236,0.215,0.175]
    var heights: List[Float32] = [0.12,0.158,0.18,0.18,0.158,0.12]
    var offsets = List[Float32](length=6,fill=0.031)
    for row in range(2):
        mesh.add_lathe_z(zs,widths,heights,offsets,segments=48,
                         offset=Vec3(Float32(2*row-1)*0.222,0,0))
    return mesh^.finish()


def cover_mark(side: Int) -> NativeMesh:
    # Engraver-style V12 mark, laid out down the bank along the long axis.
    var m = MeshBuilder()
    var points: List[Vec2] = [Vec2(0,1),Vec2(.40,0), Vec2(.40,0),Vec2(.80,1),
        Vec2(1.08,.78),Vec2(1.37,1), Vec2(1.37,1),Vec2(1.37,0), Vec2(1.10,0),Vec2(1.66,0),
        Vec2(1.93,.85),Vec2(2.10,1), Vec2(2.10,1),Vec2(2.47,1),
        Vec2(2.47,1),Vec2(2.62,.80), Vec2(2.62,.80),Vec2(2.54,.57),
        Vec2(2.54,.57),Vec2(1.95,0), Vec2(1.95,0),Vec2(2.66,0)]
    for i in range(0,len(points),2):
        var a = points[i]
        var b = points[i+1]
        var p = Vec3(Float32(side)*(.05-.10*a.y),.013,Float32(side)*(.125*a.x-.165))
        var q = Vec3(Float32(side)*(.05-.10*b.y),.013,Float32(side)*(.125*b.x-.165))
        m.add_cylinder(p,q,.0065,.0065,6)
    return m^.finish()


def timing_shield() -> NativeMesh:
    var p = List[Vec2]()
    p.append(Vec2(-0.215,-0.78))
    p.append(Vec2( 0.220,-0.78))
    p.append(Vec2( 0.445,0.38))
    p.append(Vec2( 0.479,0.53))
    p.append(Vec2( 0.442,0.67))
    p.append(Vec2( 0.329,0.75))
    p.append(Vec2(-0.321,0.75))
    p.append(Vec2(-0.442,0.68))
    p.append(Vec2(-0.478,0.53))
    p.append(Vec2(-0.438,0.37))
    return extrude(p, 0.14, bevel=0.028)


def add_bank(mut stage: Stage3D, mut parts: Assembly, side: Int):
    var b = Float32(side)
    var rot = Vec3(0,0,-32.5*b)
    var red = mat_pbr(Vec3(0.55,0.018,0.037), roughness=0.36, metallic=0.26)
    var cast = mat_pbr(Vec3(0.32,0.33,0.35), roughness=0.40, metallic=0.70)
    var iron = mat_pbr(Vec3(0.078,0.089,0.101), roughness=0.43, metallic=0.58)
    var nickel = mat_pbr(Vec3(0.69,0.67,0.61), roughness=0.22, metallic=0.83)
    var black = mat_pbr(Vec3(0.020,0.023,0.028), roughness=0.40, metallic=0.25)
    var center = 0.044*b
    put(stage,parts,box(0.73,0.72,3.39,bevel=0.09),iron,"block",side,bank_pos(side,0.80,0,center),rot)
    put(stage,parts,box(0.85,0.29,3.50,bevel=0.05),cast,"head",side,bank_pos(side,1.30,0,center),rot)
    put(stage,parts,box(0.89,0.055,3.58,bevel=0.014),black,"cover",side,bank_pos(side,1.515,0,center),rot)
    put(stage,parts,cam_cover(),red,"cover",side,bank_pos(side,1.65,0,center),rot)
    put(stage,parts,cam_bosses(),red,"cover",side,bank_pos(side,1.65,0,center),rot)
    var badge_center = bank_pos(side,1.879,0.222,center-0.06)
    put(stage,parts,box(0.15,0.023,0.49,bevel=0.008),black,"cover",side,badge_center,rot)
    put(stage,parts,cover_mark(side),nickel,"cover",side,badge_center,rot)
    var rib = box(0.021,0.018,3.13,bevel=0.004)
    for line in range(4):
        var across = Float32(0.19)+Float32(line//2)*0.094
        if line%2 == 0:
            across = -across
        var offset = (abs(across)-0.222)/0.236
        var crown = 1.65+0.031+0.18*sqrt(1-offset*offset)
        put(stage,parts,rib,nickel,"cover",side,bank_pos(side,crown+0.006,across,center),rot)
    var bolt = cylinder(0.034,0.034,0.030,6,False)
    var coil = box(0.172,0.066,0.214,bevel=0.023)
    for j in range(6):
        var z = 1.40 - 0.56*Float32(j) + center
        put(stage,parts,coil,black,"cover",side,bank_pos(side,1.797,0,z),rot)
        for edge in range(2):
            var edge_sign = Float32(2*edge-1)
            put(stage,parts,bolt,nickel,"cover",side,bank_pos(side,1.55,0.44*edge_sign,z+0.10),rot)
    put(stage,parts,timing_shield(),cast,"drive",side,bank_pos(side,1.05,0,1.82+center),rot)
    for j in range(2):
        var across = 0.256*Float32(2*j-1)
        var pos = bank_pos(side,1.545,across,1.924+center)
        put(stage,parts,cylinder(0.168,0.182,0.091,32),nickel,"drive",side,pos,Vec3(90,0,0))
        put(stage,parts,cylinder(0.045,0.045,0.034,6,False),iron,"drive",side,pos+Vec3(0,0,0.057),Vec3(90,0,0))
        put(stage,parts,torus(0.152,0.007,40,6),cast,"drive",side,pos+Vec3(0,0,0.046),Vec3(90,0,0))
        # Pressed ridges follow the timing chain down to the crank.
        var bead: List[Vec3] = [bank_pos(side,0.54,across*0.56,1.899+center),
                                bank_pos(side,0.82,across*0.69,1.899+center),
                                bank_pos(side,1.345,across,1.899+center)]
        put(stage,parts,tube(bead,radius=0.011,segs=8,sides=8),nickel,"drive",side)
    for j in range(6):
        var dist: Float32 = Float32(0.42 if j < 4 else 0.22)
        var h: Float32 = Float32(1.68 if j < 2 else (1.37 if j < 4 else 0.48))
        var pos = bank_pos(side,h,dist*Float32(2*(j%2)-1),1.907+center)
        put(stage,parts,bolt,iron,"drive",side,pos,Vec3(90,0,0))

    # Helical valve springs and eccentric lobes live below the removable covers.
    var helix = List[Vec3]()
    for i in range(61):
        var u = Float32(i)/60
        helix.append(Vec3(0.066*cos(4*TAU*u),0.18*u-0.09,0.066*sin(4*TAU*u)))
    var spring = tube(helix, radius=0.012, segs=60, sides=5)
    for cam in range(2):
        var a = (Float32(cam)*2-1)*0.206
        put(stage,parts,cylinder(0.046,0.046,3.42,20),nickel,"head",side,bank_pos(side,1.59,a,center),Vec3(90,0,0))
        for j in range(6):
            var z = 1.40 - 0.56*Float32(j) + center
            put(stage,parts,spring,nickel,"head",side,bank_pos(side,1.435,a,z),rot)
            var theta = (Float32(j)+Float32(cam)*0.43)*2.094
            var pivot = bank_pos(side,1.59,a,z)
            var eccentric = bank_pos(side,1.59+0.036*cos(theta),a+0.036*sin(theta),z)-pivot
            var lobe = MeshBuilder()
            lobe.add_cylinder(eccentric+Vec3(0,0,-0.043),eccentric+Vec3(0,0,0.043),0.094,0.094,32)
            put(stage,parts,lobe^.finish(),iron,"head",side,pivot,name="Cam lobe")


def airbox() -> NativeMesh:
    # Stadium-shaped cross section. Rounded stations at both ends retain a
    # broad, nearly flat crown where reflections reveal the curvature.
    var m = MeshBuilder()
    var radii: List[Float32] = [0.008,0.40,0.67,0.85,0.95,1.0,1.0,0.95,0.85,0.67,0.40,0.008]
    var z: List[Float32] = [-1.55,-1.52,-1.45,-1.36,-1.23,-1.03,0.99,1.19,1.32,1.41,1.48,1.51]
    for row in range(len(z)):
        var prev = max(0,row-1)
        var nxt = min(len(z)-1,row+1)
        var slope = (radii[nxt]-radii[prev])/(z[nxt]-z[prev])
        for k in range(49):
            var t = TAU*Float32(k)/48
            var c = cos(t)
            var s = sin(t)
            var px = 0.80*sqrt(abs(c))*Float32(1 if c >= 0 else -1)
            var py = 0.30*sqrt(abs(s))*Float32(1 if s >= 0 else -1)
            var n = Vec3(c*sqrt(abs(c))/0.80, s*sqrt(abs(s))/0.30, 0)
            n.z = -slope*(n.x*px+n.y*py)
            _ = m.add_vertex(Vec3(px*radii[row],py*radii[row],z[row]),n,Float32(k)/48, (z[row]+1.55)/3.06)
            if k > 0 and row > 0:
                var v = row*49+k
                m.add_quad(v-50,v-49,v,v-1)
    return m^.finish()


def add_bodywork(mut stage: Stage3D, mut parts: Assembly):
    var dark = mat_pbr(Vec3(0.038,0.043,0.050), roughness=0.38, metallic=0.61)
    var alloy = mat_pbr(Vec3(0.37,0.38,0.39), roughness=0.29, metallic=0.76)
    put(stage,parts,box(1.24,0.57,3.46,bevel=0.12),dark,"block",0,Vec3(0,1.19,0))
    put(stage,parts,box(1.09,0.23,3.33,bevel=0.08),alloy,"block",0,Vec3(0,0.82,0))
    for s in range(2):
        add_bank(stage,parts,2*s-1)
    var weave = TexCanvas(256,256)
    for y in range(256):
        for x in range(256):
            var warp = (x+y)//4
            var weft = (256+y-x)//4
            var strand = (x+y)%4 if (warp+weft//2)%3 != 0 else (256+y-x)%4
            var v = UInt32(121+14*strand)
            weave.pixels[y*256+x] = 0xFF000000 | (v << 16) | (v << 8) | v
    var carbon = mat_pbr(Vec3(0.11,0.12,0.141),roughness=0.24,metallic=0.34,albedo_tex=weave,clearcoat=0.85)
    put(stage,parts,airbox(),carbon,"intake",0,Vec3(0,3.135,-0.06))
    var profile: List[Vec2] = [Vec2(0.18,-0.31),Vec2(0.179,-0.14),Vec2(0.162,0.025),
                             Vec2(0.168,0.16),Vec2(0.201,0.26),Vec2(0.218,0.29),
                             Vec2(0.212,0.302),Vec2(0.195,0.292),Vec2(0.154,0.205),
                             Vec2(0.137,0.035),Vec2(0.146,-0.20)]
    var trumpet = lathe(profile,48)
    for s in range(2):
        var b = 2*s-1
        put(stage,parts,trumpet,dark,"intake",b,Vec3(Float32(b)*0.345,3.12,1.54),Vec3(90,0,0))
        put(stage,parts,torus(0.175,0.014,32,8),alloy,"intake",b,Vec3(Float32(b)*0.345,3.12,1.46),Vec3(90,0,0))
        for j in range(6):
            var path = List[Vec3]()
            var z = 1.40-0.56*Float32(j)
            path.append(bank_pos(b,1.46,-0.38,z))
            path.append(Vec3(Float32(b)*0.36,2.56,z))
            path.append(Vec3(Float32(b)*0.27,2.70,z-0.04))
            path.append(Vec3(Float32(b)*0.43,2.94,z-0.04))
            put(stage,parts,tube(path,radius=0.099,segs=11,sides=12),alloy,"intake",b)
        for j in range(3):
            put(stage,parts,box(0.035,0.094,0.105,bevel=0.012),alloy,"intake",b,
                Vec3(Float32(b)*0.797,3.04,Float32(j)*0.83-0.84))
