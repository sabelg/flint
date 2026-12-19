"""Photographed botanical specimens trained around the iron sales hall."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D

comptime GOLDEN_ANGLE = Float32(2.399963)
comptime PI = Float32(3.141593)

def variation(seed: Int, salt: Int) -> Float32:
    var n = UInt32(seed + 127) * UInt32(2654435761) + UInt32(salt + 1) * UInt32(2246822519)
    n ^= n >> 16
    n *= UInt32(3266489917)
    return Float32(n & 65535) / 65535

def leaf(mut mesh: MeshBuilder, root: Vec3, angle: Float32, span: Float32,
        rise: Float32, arch: Float32, width: Float32, twist: Float32, tile: Int,
        color: UInt32, bands: Int = 5):
    """Bend the photographed blade along its midrib and fold the lateral margins."""
    var forward = Vec3(cos(angle), 0, sin(angle))
    var across = Vec3(-sin(angle), 0, cos(angle))
    var u = Float32(tile % 4) * .25
    var v = Float32(tile // 4) * .5
    var start = mesh.mesh.vertex_count()
    for row in range(bands + 1):
        var t = Float32(row) / Float32(bands)
        var bend = sin(PI*t)
        var spine = root + forward*(span*t) + Vec3(0, rise*t+arch*bend, 0)
        var pitch = rise + arch*PI*cos(PI*t)
        var normal = (Vec3(0,span,0) - forward*pitch).normalized()
        for i in range(3):
            var side = Float32(i-1)
            var p = spine + across*(width*.5*side)
            p.y += width*(.14*side*twist*t + .08*side*side*bend)
            var n = (normal + across*(.18*side*bend)).normalized()
            _ = mesh.add_vertex(p,n,u+.003+Float32(i)*.122,v+.496-.492*t,color)
        if row > 0:
            var k = start + (row-1)*3
            mesh.add_quad(k,k+1,k+4,k+3)
            mesh.add_quad(k+1,k+2,k+5,k+4)

def crown(mut leaves: MeshBuilder, p: Vec3, size: Float32, seed: Int, broad: Bool = False):
    # Outer mature fronds hang over the rim. Young fronds stand nearer the crown.
    var count = 10 if broad else 13
    for j in range(count):
        var a = Float32(j)*GOLDEN_ANGLE + variation(seed,1)*6.2832
        var t = Float32(j)/Float32(count)
        var length = size*(.86+.30*variation(seed,j+2))
        var tile = 3 + (j+seed)%2 if broad else (j+seed)%3
        var w = length*Float32(.35 if broad else .27)
        var tint = UInt32(0xffd2dcad) + UInt32((j+seed)%5)*0x0009080d
        leaf(leaves,p,a,length*(1.05-.59*t),length*(.07+1.10*t),
             length*(.24+.16*variation(seed,j+8)),w,variation(seed,j+14)*2-1,tile,tint)

def ground_cover(mut leaves: MeshBuilder, p: Vec3, size: Float32, seed: Int):
    for j in range(7):
        var a = Float32(j)*GOLDEN_ANGLE+Float32(seed)*.73
        leaf(leaves,p,a,size*(.6+.45*variation(seed,j)),size*(.17+.45*variation(j,seed)),size*.16,
             size*.35,variation(seed,j)*2-1,3+j%2,0xffd1dfa4,3)
    if seed%4 == 1:
        var tip=p+Vec3(.06,size*.50,0)
        leaf(leaves,tip,Float32(seed),size*.17,.015,.018,size*.17,0,5,0xffd9d1ec,2)

def vine(mut leaves: MeshBuilder, mut wood: MeshBuilder, root: Vec3, angle: Float32,
        length: Float32, seed: Int):
    var dir = Vec3(cos(angle),0,sin(angle))
    var cross = Vec3(-sin(angle),0,cos(angle))
    var prev = root
    for j in range(1,8):
        var t = Float32(j)/7
        var drop = -.36*sin(t*PI) - .12*t
        var p = root+dir*(length*t)+Vec3(0,drop,0)+cross*(.08*sin(t*6+Float32(seed)))
        wood.add_cylinder(prev,p,.021*(1.1-.47*t),.020*(1.1-.47*t),segments=5,color=0xff6a5944)
        prev=p
        for k in range(3):
            var a = angle + Float32(2*(k%2)-1)*(.71+.80*variation(seed+j,k))
            var h = variation(seed,j+k)*.18
            var leaflet = 7 if (seed+j+k)%5==0 else 3+(j+k)%2
            leaf(leaves,p,a,.22+.17*variation(j,seed+k),h-.12,.065,.15,.6,leaflet,0xffadc98a,3)
        if (seed+j)%3 != 1: continue
        var bunch = .42 + .40*variation(seed,j)
        for k in range(11):
            var s = Float32(k)/11
            var a = Float32(k)*GOLDEN_ANGLE+angle
            var petal = bunch*(.19-.11*s)
            var node = p + Vec3(.05*sin(s*3),-.02-bunch*s,.025*sin(s*7))
            leaf(leaves,node,a,petal,-petal*.96,petal*.12,petal*1.16,.55,6,
                 UInt32(0xffb3a6c4)+UInt32((j+k)%4)*0x000a0a08,3)

def garden(mut stage: Stage3D) raises:
    var greens = MeshBuilder(double_sided=True)
    var wood = MeshBuilder()
    for side in range(2):
        var sign = Float32(2*side-1)
        # Table specimens and moss around the fern stools inside the rear arcade.
        for i in range(5):
            var z = -6.84 + Float32(i)*.40
            var x = sign*Float32(5.57 if i%2 else 5.00)
            crown(greens,Vec3(x,.64,z),.66+.35*variation(i,side),i+side*9,i%3==1)
        for i in range(16):
            var z = -7.20 + .16*Float32(i)
            var x = sign*(4.63+.98*variation(i+9,side+6))
            ground_cover(greens,Vec3(x,.65,z),.16+.17*variation(i,side),i+side*31)
        # A line of cooler foliage sits against the dark plum display walls.
        for i in range(27):
            var z = -7.30+Float32(i)*.43
            var x = sign*(7.33+.30*variation(i,side))
            var size = .42+.43*variation(i,side+2)
            crown(greens,Vec3(x,.24,z),size,i+31*side,i%4==0)
        # Compact, pale nursery stock in the two freestanding sample troughs.
        for i in range(12):
            var x = sign*(4.32 + Float32(i%2)*.51)
            var z = 2.04 + Float32(i//2)*.38
            var p = Vec3(x,.33,z)
            if i%3==0:
                crown(greens,p,.32+.15*variation(i,side),i+2*side)
            else:
                ground_cover(greens,p,.27+.12*variation(i,side),i+22*side)
        for i in range(8):
            var z = -8.0+Float32(i)*1.53
            var y = 3.35+.19*sin(Float32(i)*1.3)
            vine(greens,wood,Vec3(sign*7.81,y,z),PI*.5,1.57,side*10+i)
        # Ivy trained between the high rear transoms, clear of the central clock face.
        for i in range(3):
            var x = sign*(2.9+Float32(i)*1.85)
            vine(greens,wood,Vec3(x,4.55,-8.12),PI if side==0 else 0,1.82,18+i+side*11)
        # Older stems corkscrew up the end post; the lowest sprays fall from the beam.
        for k in range(2):
            var last=Vec3(sign*7.80,.08,3.45)
            for j in range(1,17):
                var t=Float32(j)/16
                var a=t*10.4+Float32(k)*2.8
                var p=Vec3(sign*7.8+.14*cos(a),.08+t*3.27,3.45+.14*sin(a))
                wood.add_cylinder(last,p,.065-.025*t,.065-.027*t,segments=7,color=0xff79654b)
                last=p
                if j%4==0:
                    leaf(greens,p,a,.39,.13,.095,.23,.5,4,0xffa7bd85)
    var botanical = mat_pbr(Vec3(.98,.99,.93),roughness=.69,
        albedo_tex=stage.load_texture("examples/sketches/fern_exchange/herbarium.png"))
    botanical.asset.alpha_cutoff=.33
    botanical.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(greens^.finish(),botanical,cast_shadows=False,name="Fern rosettes, periwinkle and hanging wisteria")
    _=stage.add(wood^.finish(),mat_pbr(Vec3(.91,.92,.82),roughness=.86),name="Trained lianas")
