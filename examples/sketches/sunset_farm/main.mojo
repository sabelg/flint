"""Walkable MassGIS and USGS reconstruction of Sunset Farm, Amherst."""
from std.math import cos, sin, sqrt, floor, min, max
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime ASSETS = "examples/sketches/sunset_farm/"


def word(data: List[UInt8], at: Int) -> Int:
    return Int(data[at]) + 256 * Int(data[at + 1])


def metres(data: List[UInt8], at: Int) -> Float32:
    var n = word(data, at)
    return Float32(n - 65536 if n >= 32768 else n) * .01


def elev(h: List[UInt8], i: Int, j: Int) -> Float32:
    return Float32(word(h, 2 * (89 * j + i))) * .01


def ground(h: List[UInt8], x: Float32, z: Float32) -> Float32:
    var gx = min(Float32(87.9999), max(Float32(0), (x + 132) * .25))
    var gz = min(Float32(87.9999), max(Float32(0), (z + 164) * .25))
    var i = Int(gx)
    var j = Int(gz)
    var u = gx - Float32(i)
    var v = gz - Float32(j)
    var b = elev(h, i+1, j)
    var c = elev(h, i, j+1)
    if u+v <= 1:
        return elev(h, i, j)*(1-u-v) + b*u + c*v
    return elev(h, i+1, j+1)*(u+v-1) + b*(1-v) + c*(1-u)


def face(mut mesh: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, color: UInt32):
    var normal = (b-a).cross(c-a).normalized()
    if normal.y < -.5:
        normal = normal * -1
    var start = mesh.mesh.vertex_count()
    _ = mesh.add_vertex(a, normal, 0, 0, color)
    _ = mesh.add_vertex(b, normal, 1, 0, color)
    _ = mesh.add_vertex(c, normal, 0, 1, color)
    mesh.add_tri(start, start+1, start+2)


def card(mut mesh: MeshBuilder, base: Vec3, width: Float32, height: Float32,
         angle: Float32, u0: Float32, v0: Float32, u1: Float32, v1: Float32):
    var axis = Vec3(cos(angle),0,sin(angle))*(width*.5)
    var up = Vec3(0,height,0)
    var normal = Vec3(0,.95,.15)
    var i = mesh.mesh.vertex_count()
    _ = mesh.add_vertex(base-axis,normal,u0,v1)
    _ = mesh.add_vertex(base+axis,normal,u1,v1)
    _ = mesh.add_vertex(base+axis+up,normal,u1,v0)
    _ = mesh.add_vertex(base-axis+up,normal,u0,v0)
    mesh.add_quad(i,i+1,i+2,i+3)


def tree(mut mesh: MeshBuilder, r: Float32, seed: Int):
    var narrow = seed%5==0
    var width = r*Float32(1.2 if narrow else 2.65)
    var tall = r*(2.7+Float32(seed%11)*.065)
    for i in range(3):
        card(mesh,Vec3(),width,tall,Float32(seed)+Float32(i)*1.0472,
             Float32(.635 if narrow else .001),.001,Float32(.85 if narrow else .543),.553)


def bed(mut mesh: MeshBuilder, h: List[UInt8], pos: Vec3, dx: Float32, dz: Float32, crop: Int):
    var length = 2*sqrt(dx*dx+dz*dz)
    var side = Vec3(2*dz/length,0,-2*dx/length)
    var n = Int(length/.8)
    for i in range(n+1):
        var t = 2*Float32(i)/Float32(n)-1
        var p = Vec3(t*dx,ground(h,pos.x+t*dx,pos.z+t*dz)-pos.y,t*dz)
        for k in range(2):
            var stem = p + side*Float32(.28 if k else -.28)
            var width = .64+Float32((i*7+k)%5)*.035
            var flower = crop==3
            for j in range(2):
                card(mesh,stem,width,width*.77,Float32(i+k)+Float32(j)*1.5708,
                     Float32(.503 if flower else .001),.566,Float32(.999 if flower else .5),.992)


def detail_ground(mut stage: Stage3D, h: List[UInt8]) raises:
    var colors = read_bytes(ASSETS+"ground-colors.bin")
    if len(colors)!=177*177*3:
        raise Error("Missing aerial ground colors")
    var mat = mat_pbr(Vec3(1,1,1),roughness=1,albedo_tex=stage.load_texture(ASSETS+"soil.jpg"))
    var mesh = MeshBuilder()
    for j in range(177):
        for i in range(177):
            var x = Float32(i*2-132)
            var z = Float32(j*2-164)
            var k = 3*(j*177+i)
            var color = UInt32(0xFF000000)+(UInt32(colors[k])<<16)+(UInt32(colors[k+1])<<8)+UInt32(colors[k+2])
            var n = Vec3(ground(h,x-1,z)-ground(h,x+1,z),2,ground(h,x,z-1)-ground(h,x,z+1))
            _ = mesh.add_vertex(Vec3(x,ground(h,x,z),z),n,x*.74,z*.74,color)
    for j in range(176):
        for i in range(176):
            var a = j*177+i
            mesh.add_tri(a,a+177,a+1)
            mesh.add_tri(a+178,a+1,a+177)
    _ = stage.add(mesh^.finish(),mat,name="Walking surface")


def main() raises:
    var h = read_bytes(ASSETS+"heights.bin")
    if len(h)!=89*89*2:
        raise Error("Missing Sunset Farm elevation grid")
    var stage = Stage3D("Sunset Farm",width=1200,height=780,mood="overcast_studio")
    stage.set_camera(Vec3(10,ground(h,10,18)+1.68,18),Vec3(-3,ground(h,-3,-2)+2,-2),fov_deg=65)
    stage.sun(azimuth_deg=-42,elevation_deg=48,intensity=1.7)
    stage.set_environment_intensity(1.65)
    stage.set_exposure(1.7)
    var terrain = MeshBuilder()
    for j in range(89):
        for i in range(89):
            var x = Float32(4*i-132)
            var z = Float32(4*j-164)
            var dx = elev(h,max(i-1,0),j)-elev(h,min(i+1,88),j)
            var dz = elev(h,i,max(j-1,0))-elev(h,i,min(j+1,88))
            _ = terrain.add_vertex(Vec3(x,elev(h,i,j),z),Vec3(dx,8,dz),1-Float32(i)/88,Float32(j)/88)
    for j in range(88):
        for i in range(88):
            var a = j*89+i
            terrain.add_tri(a,a+89,a+1)
            terrain.add_tri(a+90,a+1,a+89)
    var tex = stage.load_texture(ASSETS+"ground.jpg")
    var white = Vec3(1,1,1)
    _ = stage.add(terrain^.finish(),mat_pbr(white,roughness=1,albedo_tex=tex),name="Terrain")
    detail_ground(stage,h)
    var leaves = stage.load_texture(ASSETS+"foliage.png")
    var data = read_bytes(ASSETS+"objects.bin")
    var at = 0
    var id = 0
    while at < len(data):
        if at+9 > len(data):
            raise Error("Truncated farm object header")
        var kind = Int(data[at])
        var pos = Vec3(metres(data,at+1),metres(data,at+5),metres(data,at+3))
        var size = word(data,at+7)
        at += 9
        if at+size > len(data):
            raise Error("Truncated farm object")
        var m = MeshBuilder()
        if kind==1 and size%27==0:
            for k in range(at,at+size,27):
                var pts = List[Vec3]()
                for v in range(3):
                    var n = k+9*v
                    pts.append(Vec3(metres(data,n),metres(data,n+2),metres(data,n+4)))
                var color = UInt32(0xFF000000) + (UInt32(data[k+6]) << 16) + (UInt32(data[k+7]) << 8) + UInt32(data[k+8])
                face(m,pts[0],pts[1],pts[2],color)
        elif kind==2 and size==5:
            bed(m,h,pos,metres(data,at),metres(data,at+2),Int(data[at+4]))
        elif kind==3 and size==3:
            tree(m,metres(data,at),Int(data[at+2]))
        else:
            raise Error("Invalid Sunset Farm object record")
        var material = mat_pbr(white,roughness=.94,albedo_tex=leaves if kind!=1 else -1)
        if kind!=1:
            material.asset.alpha_cutoff = .42
            m.mesh.alpha_mode = 1
            m.mesh.alpha_cutoff = .42
        _ = stage.add(m^.finish(),material,pos=pos,name="Object "+String(id))
        at += size
        id += 1
    stage.run()
