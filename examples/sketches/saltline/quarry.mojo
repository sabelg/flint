"""Quarry architecture and wraparound skyline, in metres in the course coordinate system."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.shapes import cylinder, sphere
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from course import TAU, track

comptime ASSETS = "examples/sketches/saltline/assets/"


def surface(mut mesh: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3,
            u0: Float32, v0: Float32, u1: Float32, v1: Float32,
            color: UInt32 = 0xFFFFFFFF):
    var n=(b-a).cross(d-a).normalized()
    var i=mesh.add_vertex(a,n,u0,v0,color)
    _=mesh.add_vertex(b,n,u1,v0,color)
    _=mesh.add_vertex(c,n,u1,v1,color)
    _=mesh.add_vertex(d,n,u0,v1,color)
    mesh.add_quad(i,i+1,i+2,i+3)


def beam(mut m: MeshBuilder, a: Vec3, b: Vec3, width: Float32, color: UInt32):
    var axis=(b-a).normalized()
    var ref_axis=Vec3(0,1,0)
    if abs(axis.y)>.9: ref_axis=Vec3(1,0,0)
    var u=axis.cross(ref_axis).normalized()*(width*.5)
    var v=axis.cross(u)
    var rim: List[Vec3]=[u+v,v-u,(u+v)*Float32(-1),u-v]
    for j in range(4):
        var k=(j+1)%4
        surface(m,a+rim[j],a+rim[k],b+rim[k],b+rim[j],0,0,1,1,color)
    surface(m,b+rim[0],b+rim[1],b+rim[2],b+rim[3],0,0,1,1,color)
    surface(m,a+rim[3],a+rim[2],a+rim[1],a+rim[0],0,0,1,1,color)


def skyline(mut stage: Stage3D) raises:
    var wall=MeshBuilder()
    for i in range(96):
        var a=Float32(i)*TAU/96
        var b=Float32(i+1)*TAU/96
        var left=Vec3(700*cos(a),-44,700*sin(a))
        var right=Vec3(700*cos(b),-44,700*sin(b))
        var rise=Vec3(0,465,0)
        # Uniform normals keep the baked distant light consistent around the loop.
        var n=Vec3(0,1,0)
        var u=Float32(i)/48
        var v=Float32(i+1)/48
        var j=wall.add_vertex(left,n,u,1)
        _=wall.add_vertex(right,n,v,1)
        _=wall.add_vertex(right+rise,n,v,0)
        _=wall.add_vertex(left+rise,n,u,0)
        wall.add_quad(j,j+1,j+2,j+3)
    var tex=stage.load_texture(ASSETS+"altiplano.jpg")
    var sky=mat_pbr(Vec3(.02,.02,.02),roughness=1,albedo_tex=tex)
    sky.asset.emissive=Vec3(.96,.96,.96)
    _=stage.add(wall^.finish(),sky,name="Altiplano horizon")


def bridges(mut stage: Stage3D) raises:
    var steel=MeshBuilder()
    var signs=MeshBuilder()
    for sector in range(4):
        var t=Float32(sector)*TAU/4
        # Build the bridge across the actual bank; preserve headroom in every lane.
        var top=Float32(7.6)
        for side in range(2):
            var lane=Float32(1-2*side)*9.8
            for end in range(2):
                var a=t+.018*Float32(end)
                beam(steel,track(a,lane,-2),track(a,lane,top+1.6),.46,0xFFDC8553)
            for j in range(4):
                var h=Float32(j)*2
                beam(steel,track(t,lane,h),track(t+.018,lane,h+1.8),.19,0xFF536768)
        for end in range(2):
            var a=t+.018*Float32(end)
            for row in range(2):
                var h=top+Float32(row)*1.5
                beam(steel,track(a,-9.8,h),track(a,9.8,h),.23,0xFF39494F)
            for j in range(10):
                var x=Float32(j)*1.96-9.8
                beam(steel,track(a,x,top),track(a,x+.98,top+1.5),.14,0xFFCABFA8)
                beam(steel,track(a,x+.98,top+1.5),track(a,x+1.96,top),.14,0xFFCABFA8)
                if end==0:
                    beam(steel,track(t,x,top+1.5),track(t+.018,x,top+1.5),.16,0xFF687474)
        var s=t-.003
        var v=Float32(sector)*.25
        surface(signs,track(s,-6.4,top+1.7),track(s,6.4,top+1.7),
                track(s,6.4,top-.30),track(s,-6.4,top-.30),.001,v+.002,.999,v+.248)
    # A marshal tree sits past the grid, in view of the starting pilot.
    var pole=track(.103,-9.2,.6)
    beam(steel,pole,pole+Vec3(0,5.2,0),.29,0xFF39494F)
    beam(steel,pole+Vec3(0,2.45,0),pole+Vec3(0,5.6,0),.85,0xFF263943)
    var lens=mat_pbr(Vec3(.18,.18,.16),roughness=.25)
    for light in range(3):
        var lamp=pole+Vec3(-.48,4.97-Float32(light)*.93,0)
        _=stage.add(sphere(.345,segs=14),lens,pos=lamp,name="Marshal light")
    _=stage.add(steel^.finish(),mat_pbr(Vec3(1,1,1),roughness=.54,metallic=.22),name="Timing bridge lattice")
    var tex=stage.load_texture(ASSETS+"course-signs.jpg")
    _=stage.add(signs^.finish(),mat_pbr(Vec3(1,1,1),roughness=.75,albedo_tex=tex),name="Sector signs")


def brine_works(mut stage: Stage3D) raises:
    var deck=MeshBuilder()
    surface(deck,Vec3(-700,-2.48,-700),Vec3(-700,-2.48,700),Vec3(700,-2.48,700),
            Vec3(700,-2.48,-700),0,0,78,78)
    var tex=stage.load_texture(ASSETS+"brine.jpg")
    _=stage.add(deck^.finish(),mat_pbr(Vec3(.8,1,.96),roughness=.36,albedo_tex=tex),name="Salt lake")
    # Shallow brine pans share dividing levees. The white crust picks out the
    # working shoreline in the sweeping turn past the separators.
    var pans=MeshBuilder()
    for row in range(3):
        for col in range(4):
            var x=-47+Float32(col)*19
            var z=2+Float32(row)*13
            var a=Vec3(x,-1.97,z)
            var b=a+Vec3(0,0,12.4)
            var c=b+Vec3(18.4,0,0)
            var d=a+Vec3(18.4,0,0)
            var salt=UInt32(0xFFE0D6BB)
            var hue=UInt32(0xFF65ADAE if (col+row)%3==0 else 0xFF9EBCAF)
            surface(pans,a,b,c,d,0,0,1,1,hue)
            beam(pans,a,b,.85,salt)
            beam(pans,b,c,.85,salt)
            if row==0: beam(pans,a,d,.85,salt)
            if col==3: beam(pans,d,c,.85,salt)
    _=stage.add(pans^.finish(),mat_pbr(Vec3(.95,.97,.92),roughness=.68),name="Evaporation pans")
    var plant=MeshBuilder()
    var wall=mat_pbr(Vec3(.73,.82,.78),roughness=.62,metallic=.23)
    var rust=mat_pbr(Vec3(.74,.29,.12),roughness=.58)
    for i in range(4):
        var x=Float32(i)*10-19
        var z=Float32(i%2)*9-32
        var p=Vec3(x,3,z)
        _=stage.add(cylinder(3.9,3.9,11,segs=20),wall,pos=p,name="Brine separator")
        _=stage.add(cylinder(.82,4.04,2.1,segs=20),rust,pos=p+Vec3(0,6.5,0))
        for j in range(3):
            _=stage.add(cylinder(4.02,4.02,.22,segs=20),rust,pos=p+Vec3(0,Float32(j)*3-3,0))
        beam(plant,p+Vec3(0,8,0),p+Vec3(0,11,0),.83,0xFF556663)
        beam(plant,p+Vec3(0,11,0),Vec3(x,14,-42),.81,0xFFD9B16E)
        beam(plant,Vec3(x,-2,-42),Vec3(x,14,-42),.38,0xFF57696A)
    beam(plant,Vec3(-23,14,-42),Vec3(16,14,-42),.86,0xFFC09862)
    _=stage.add(plant^.finish(),mat_pbr(Vec3(1,1,1),metallic=.32),name="Pump manifold")
