"""Build a walkable property from a survey, terrain and optional scene edits."""
from std.math import cos, sin, sqrt, floor, min, max
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.platform.os import read_bytes, env_value
from flint.assets.json import JsonDocument, parse_json
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime ASSETS = "examples/sketches/sunset_farm/"


@fieldwise_init
struct FarmGrid(Movable):
    var samples: List[UInt8]
    var side: Int
    var step: Float32
    var x_min: Float32
    var z_min: Float32


def color_byte(value: String, offset: Int) raises -> Float32:
    var bytes = value.as_bytes()
    if len(bytes) != 7 or bytes[0] != 35:
        raise Error("Invalid edit tint")
    var n = 0
    for i in range(offset, offset+2):
        var b = Int(bytes[i])
        if b >= 48 and b <= 57:
            n = n*16+b-48
        elif b >= 65 and b <= 70:
            n = n*16+b-55
        elif b >= 97 and b <= 102:
            n = n*16+b-87
        else:
            raise Error("Invalid edit tint")
    return (Float32(n)/255)**2.2


def word(data: List[UInt8], at: Int) -> Int:
    return Int(data[at]) + 256 * Int(data[at + 1])


def metres(data: List[UInt8], at: Int) -> Float32:
    var n = word(data, at)
    return Float32(n - 65536 if n >= 32768 else n) * .01


def elev(h: FarmGrid, i: Int, j: Int) -> Float32:
    return Float32(word(h.samples, 2 * (h.side * j + i))) * .01


def ground(h: FarmGrid, x: Float32, z: Float32) -> Float32:
    var gx = min(Float32(h.side-1)-.0001, max(Float32(0), (x-h.x_min)/h.step))
    var gz = min(Float32(h.side-1)-.0001, max(Float32(0), (z-h.z_min)/h.step))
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


def bed(mut mesh: MeshBuilder, h: FarmGrid, pos: Vec3, dx: Float32, dz: Float32, crop: Int):
    var length = 2*sqrt(dx*dx+dz*dz)
    var side = Vec3(2*dz/length,0,-2*dx/length)
    var n = max(1, Int(length/.8))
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


def detail_ground(mut stage: Stage3D, h: FarmGrid, assets: String) raises:
    var side = 2*h.side-1
    var colors = read_bytes(assets+"ground-colors.bin")
    if len(colors)!=side*side*3:
        raise Error("Missing aerial ground colors")
    var mat = mat_pbr(Vec3(1,1,1),roughness=1,albedo_tex=stage.load_texture(ASSETS+"soil.jpg"))
    var mesh = MeshBuilder()
    for j in range(side):
        for i in range(side):
            var x = h.x_min+Float32(i)*h.step*.5
            var z = h.z_min+Float32(j)*h.step*.5
            var k = 3*(j*side+i)
            var color = UInt32(0xFF000000)+(UInt32(colors[k])<<16)+(UInt32(colors[k+1])<<8)+UInt32(colors[k+2])
            var n = Vec3(ground(h,x-1,z)-ground(h,x+1,z),2,ground(h,x,z-1)-ground(h,x,z+1))
            _ = mesh.add_vertex(Vec3(x,ground(h,x,z),z),n,x*.74,z*.74,color)
    for j in range(side-1):
        for i in range(side-1):
            var a = j*side+i
            mesh.add_tri(a,a+side,a+1)
            mesh.add_tri(a+side+1,a+1,a+side)
    _ = stage.add(mesh^.finish(),mat,name="Walking surface")


def main() raises:
    var assets = env_value("FLINT_FARM_PROPERTY")
    if assets.byte_length() == 0:
        assets = ASSETS
    else:
        assets += "/"
    var survey = parse_json(read_bytes(assets+"survey.json"))
    var grid = survey.object_get(survey.root, "grid")
    var h = FarmGrid(read_bytes(assets+"heights.bin"),
        survey.integer(survey.object_get(grid,"side")),
        Float32(survey.number(survey.object_get(grid,"step"))),
        Float32(survey.number(survey.object_get(grid,"westAxisMin"))),
        Float32(survey.number(survey.object_get(grid,"southAxisMin"))))
    if h.side < 2 or h.step <= 0 or len(h.samples)!=h.side*h.side*2:
        raise Error("Invalid farm elevation grid")
    var objects = survey.object_get(survey.root,"objects")
    var ids = List[String]()
    for _ in range(survey.array_size(objects)):
        ids.append(String())
    for i in range(len(ids)):
        var obj = survey.at(objects,i)
        var index = survey.integer(survey.object_get(obj,"meshIndex"))
        var key = survey.text(survey.object_get(obj,"id"))
        if index < 0 or index >= len(ids) or ids[index] != "" or key == "" or key in ids:
            raise Error("Duplicate or missing authored object ID or mesh index")
        ids[index] = key^
    var edits = JsonDocument()
    var overrides = -1
    var scenario = env_value("FLINT_FARM_SCENARIO")
    if scenario != "":
        edits = parse_json(read_bytes(scenario))
        overrides = edits.object_get(edits.root,"overrides")
        var version = edits.integer(edits.object_get(edits.root,"version"))
        var format = edits.text(edits.object_get(edits.root,"format"))
        var scene = edits.text(edits.object_get(edits.root,"scene"))
        if (not edits.valid or format != "flint.scene-edits" or version != 1
                or scene != survey.text(survey.object_get(survey.root,"id"))
                or overrides < 0 or edits.nodes[overrides].kind != 5):
            raise Error("Invalid scene edit document or wrong property")
        for key in edits.nodes[overrides].keys:
            if key not in ids:
                raise Error("Unknown edited object: "+key)
    var stage = Stage3D(survey.text(survey.object_get(survey.root,"title")),width=1200,height=780,mood="overcast_studio")
    var start = survey.object_get(survey.root,"start")
    var sx = Float32(survey.number(survey.at(start,0)))
    var sz = Float32(survey.number(survey.at(start,1)))
    stage.set_camera(Vec3(sx,ground(h,sx,sz)+1.68,sz),Vec3(sx+.25,ground(h,sx,sz)+1.63,sz-.97),fov_deg=65)
    stage.sun(azimuth_deg=-42,elevation_deg=48,intensity=1.7)
    stage.set_environment_intensity(1.65)
    stage.set_exposure(1.7)
    var terrain = MeshBuilder()
    for j in range(h.side):
        for i in range(h.side):
            var x = h.x_min+Float32(i)*h.step
            var z = h.z_min+Float32(j)*h.step
            var dx = elev(h,max(i-1,0),j)-elev(h,min(i+1,h.side-1),j)
            var dz = elev(h,i,max(j-1,0))-elev(h,i,min(j+1,h.side-1))
            _ = terrain.add_vertex(Vec3(x,elev(h,i,j),z),Vec3(dx,h.step*2,dz),1-Float32(i)/Float32(h.side-1),Float32(j)/Float32(h.side-1))
    for j in range(h.side-1):
        for i in range(h.side-1):
            var a = j*h.side+i
            terrain.add_tri(a,a+h.side,a+1)
            terrain.add_tri(a+h.side+1,a+1,a+h.side)
    var tex = stage.load_texture(assets+"ground.jpg")
    var white = Vec3(1,1,1)
    _ = stage.add(terrain^.finish(),mat_pbr(white,roughness=1,albedo_tex=tex),name="Terrain")
    detail_ground(stage,h,assets)
    var leaves = stage.load_texture(ASSETS+"foliage.png")
    var data = read_bytes(assets+"objects.bin")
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
            raise Error("Invalid farm object record")
        if id >= len(ids):
            raise Error("Object missing from survey")
        var edit = edits.object_get(overrides,ids[id])
        var tint = white
        var angle: Float32 = 0
        var scale: Float32 = 1
        var hidden = False
        if edit >= 0:
            var east = Float32(edits.number(edits.object_get(edit,"east"),1000))
            var south = Float32(edits.number(edits.object_get(edit,"south"),1000))
            angle = Float32(edits.number(edits.object_get(edit,"angle"),1000))
            scale = Float32(edits.number(edits.object_get(edit,"scale"),0))
            var flag = edits.object_get(edit,"hidden")
            var x = pos.x-east
            var z = pos.z+south
            var span = Float32(h.side-1)*h.step
            if (abs(east)>350 or abs(south)>350 or abs(angle)>360 or scale<.1 or scale>6
                    or x<h.x_min+1 or x>h.x_min+span-1 or z<h.z_min+1 or z>h.z_min+span-1
                    or flag<0 or edits.nodes[flag].kind!=1):
                raise Error("Invalid farm edit for "+ids[id])
            hidden = edits.boolean(flag)
            var color = edits.text(edits.object_get(edit,"tint"))
            tint = Vec3(color_byte(color,1),color_byte(color,3),color_byte(color,5))
            pos = Vec3(x,pos.y+ground(h,x,z)-ground(h,pos.x,pos.z),z)
        var material = mat_pbr(tint,roughness=.94,albedo_tex=leaves if kind!=1 else -1)
        if kind!=1:
            material.asset.alpha_cutoff = .42
            m.mesh.alpha_mode = 1
            m.mesh.alpha_cutoff = .42
        var handle = stage.add(m^.finish(),material,pos=pos,rot_deg=Vec3(0,angle,0),scale=Vec3(scale,scale,scale),name=ids[id])
        if hidden:
            _ = stage.set_visible(handle,False)
        at += size
        id += 1
    if id != len(ids):
        raise Error("Survey object missing from mesh data")
    var gate=MeshBuilder()
    for side in range(2):
        gate.add_beveled_box(Vec3(Float32(side*2-1)*1.6,.7,0),Vec3(.055,.7,.055),bevel=.015)
    for rail in range(4):
        gate.add_beveled_box(Vec3(0,.25+Float32(rail)*.32,0),Vec3(1.6,.035,.035),bevel=.012)
    _=stage.add(gate^.finish(),mat_pbr(Vec3(.53,.36,.18)),pos=Vec3(0,-100,0),name="Proposed gate")
    var tank=MeshBuilder()
    tank.add_cylinder(Vec3(0,0,0),Vec3(0,1.65,0),.95,.95)
    tank.add_cylinder(Vec3(0,1.65,0),Vec3(0,1.83,0),.95,.38)
    _=stage.add(tank^.finish(),mat_pbr(Vec3(.22,.39,.37)),pos=Vec3(0,-100,0),name="Proposed tank")
    stage.run()
