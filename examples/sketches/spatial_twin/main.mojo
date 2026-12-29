"""Build a generated twin from a compiled semantic world (see tools/spatial/worldgen)."""
from std.math import cos, sin, sqrt, min, max
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.assets.json import JsonDocument, parse_json
from flint.core.math import Mat4, Vec3
from flint.platform.os import read_bytes, env_value
from flint.procedural.botany import BotanyTreeConfig, generate_living_tree
from flint.procedural.foliage import _add_fluted_tapered_limb, _add_curved_crossfoil_sprig_pair
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime ASSETS = "examples/sketches/spatial_twin/assets/"
comptime WHITE: UInt32 = 0xFFFFFFFF


@fieldwise_init
struct Grid(Movable):
    var samples: List[UInt8]
    var nx: Int
    var nz: Int
    var step: Float32
    var x0: Float32
    var z0: Float32


def word(data: List[UInt8], at: Int) -> Int:
    return Int(data[at]) + 256 * Int(data[at + 1])


def short(data: List[UInt8], at: Int) -> Float32:
    var n = word(data, at)
    return Float32(n - 65536 if n >= 32768 else n)


def elev(g: Grid, i: Int, j: Int) -> Float32:
    return Float32(word(g.samples, 2 * (g.nx * j + i))) * .01


def ground(g: Grid, x: Float32, z: Float32) -> Float32:
    var gx = min(Float32(g.nx-1)-.0001, max(Float32(0), (x-g.x0)/g.step))
    var gz = min(Float32(g.nz-1)-.0001, max(Float32(0), (z-g.z0)/g.step))
    var i = Int(gx)
    var j = Int(gz)
    var u = gx - Float32(i)
    var v = gz - Float32(j)
    if u+v <= 1:
        return elev(g, i, j)*(1-u-v) + elev(g, i+1, j)*u + elev(g, i, j+1)*v
    return elev(g, i+1, j+1)*(u+v-1) + elev(g, i+1, j)*(1-v) + elev(g, i, j+1)*(1-u)


def rnd(seed: Int, i: Int) -> Float32:
    var h = (seed * 747796405 + i * 1891336453 + 277803737) & 0x7FFFFFFF
    h = ((h ^ (h >> 15)) * 668265263) & 0x7FFFFFFF
    h = h ^ (h >> 13)
    return Float32(h % 100003) / 100003


def num(doc: JsonDocument, obj: Int, key: String, fallback: Float32) -> Float32:
    var node = doc.object_get(obj, key)
    if node < 0:
        return fallback
    return Float32(doc.number(node))


def rgb(doc: JsonDocument, obj: Int, key: String, fallback: Vec3) -> Vec3:
    var node = doc.object_get(obj, key)
    if node < 0:
        return fallback
    return Vec3(Float32(doc.number(doc.at(node, 0))), Float32(doc.number(doc.at(node, 1))), Float32(doc.number(doc.at(node, 2))))


def limb(mut wood: MeshBuilder, pts: List[Vec3], r0: Float32, r1: Float32, sides: Int):
    var radii = List[Float32]()
    for i in range(len(pts)):
        radii.append(r0 + (r1-r0)*Float32(i)/Float32(len(pts)-1))
    _add_fluted_tapered_limb(wood, pts, radii, sides, bark_col_base=WHITE, bark_col_upper=WHITE)


def sprig(mut leaves: MeshBuilder, at: Vec3, dir: Vec3, length: Float32, centre: Vec3, radius: Float32, roll: Float32):
    _add_curved_crossfoil_sprig_pair(leaves, at, dir, length, length*.5, length*.1, at, centre, radius, roll,
        normal_transfer=.5, inner_col=0xFFB4B4B4, outer_col=WHITE)


def along(pts: List[Vec3], t: Float32) -> Vec3:
    var f = min(Float32(len(pts)-1)-.001, max(Float32(0), t*Float32(len(pts)-1)))
    var i = Int(f)
    return pts[i] + (pts[i+1]-pts[i])*(f-Float32(i))


def sapling(mut wood: MeshBuilder, mut leaves: MeshBuilder, height: Float32, radius: Float32, density: Float32, leaf: Float32, seed: Int):
    """Young grafted citrus: one staked stem, a leader, and a few ascending shoots carrying leaf sprigs."""
    var lean = Vec3((rnd(seed,1)-.5)*.14*height, 0, (rnd(seed,2)-.5)*.14*height)
    var stem = List[Vec3]()
    for i in range(8):
        var t = Float32(i)/7
        var wig = Vec3((rnd(seed,10+i)-.5)*.02, 0, (rnd(seed,20+i)-.5)*.02)*height
        stem.append(lean*(t*t) + wig + Vec3(0, -.04 + t*height*.94, 0))
    var r0 = .007 + .011*height
    limb(wood, stem, r0, .003, 7)
    var centre = Vec3(lean.x*.6, height*.62, lean.z*.6)
    var shoots = 3 + Int(height*4.2*density + rnd(seed,3)*1.5)
    for k in range(shoots):
        var th = .12 + .72*(Float32(k)+rnd(seed,30+k))/Float32(shoots)
        var base = along(stem, th)
        var az = Float32(k)*2.39996 + rnd(seed,40+k)*.8
        var el = .55 + .55*rnd(seed,50+k)
        var reach = min(radius*1.3, height*.55)*(.55+.5*rnd(seed,60+k))*(1.15-th*.5)
        var out_dir = Vec3(cos(az),0,sin(az))
        var pts = List[Vec3]()
        for i in range(5):
            var t = Float32(i)/4
            pts.append(base + (out_dir*cos(el) + Vec3(0,sin(el),0))*(reach*t) + Vec3(0, t*t*reach*.3, 0))
        limb(wood, pts, r0*(.5-.25*th), .002, 5)
        var count = 2 + Int(reach*9*density)
        for j in range(count):
            var t = .3 + .7*Float32(j)/Float32(max(1,count-1))
            var side = Float32(1 if j%2==0 else -1)
            var grow = (pts[4]-pts[3]).normalized()
            var d = (grow*(.5+.5*t) + Vec3(-out_dir.z,0,out_dir.x)*(side*.75*(1-t)) + Vec3(0,.25,0)).normalized()
            sprig(leaves, along(pts,t), d, leaf*(.75+.5*rnd(seed,100+k*8+j)), centre, max(radius,Float32(.2)), Float32(k*3+j))
    for j in range(2 + Int(height*2*density)):
        var t = .62 + .38*Float32(j)/Float32(1+Int(height*2*density))
        var az = Float32(j)*2.39996 + rnd(seed,70+j)
        var d = (Vec3(cos(az)*.6*(1.05-t), .8, sin(az)*.6*(1.05-t))).normalized()
        sprig(leaves, along(stem,t), d, leaf*(.8+.4*rnd(seed,80+j)), centre, max(radius,Float32(.2)), Float32(j)*1.7)


def low_plant(mut leaves: MeshBuilder, height: Float32, radius: Float32, seed: Int):
    """Unclassified small plant: short leafy shoots rising from one foot."""
    var count = 5 + Int(radius*9)
    var size = min(Float32(.34), max(Float32(.12), height*.75))
    for j in range(count):
        var az = Float32(j)*2.39996 + rnd(seed,j)
        var tilt = .2 + .7*rnd(seed,20+j)
        var d = Vec3(cos(az)*sin(tilt), cos(tilt), sin(az)*sin(tilt))
        var at = Vec3(cos(az), 0, sin(az))*(radius*.3*rnd(seed,40+j)) + Vec3(0, max(Float32(0), height-size)*rnd(seed,50+j), 0)
        sprig(leaves, at, d, size*(.7+.5*rnd(seed,60+j)), Vec3(0,height*.5,0), max(radius,Float32(.2)), Float32(j))


def canopy(mut leaves: MeshBuilder, height: Float32, radius: Float32, trunk: Float32, density: Float32, leaf: Float32, seed: Int) -> NativeMesh:
    """Mature broadleaf tree: space-colonization skeleton from flint.procedural.botany, leaf sprigs clustered at its shoots."""
    var cfg = BotanyTreeConfig(78, UInt32(max(1, seed)))
    cfg.trunk_height_m = trunk
    cfg.crown_radius_m = radius
    cfg.crown_height_m = height - trunk
    cfg.step_len_m = max(Float32(.2), radius*.085)
    cfg.influence_dist_m = radius*.85
    cfg.kill_dist_m = max(Float32(.28), radius*.12)
    cfg.tip_radius_m = .018
    cfg.radial_segments = 8
    var tree = generate_living_tree(cfg)
    var centre = Vec3(0, trunk + (height-trunk)*.55, 0)
    var per = max(4, min(40, Int(1500*density*radius*radius/9) // max(1, len(tree.anchors))))
    var reach = max(Float32(.35), radius*.22)
    for i in range(len(tree.anchors)):
        var a = tree.anchors[i]
        for j in range(per):
            var az = Float32(i*7+j)*2.39996
            var up = rnd(seed,i*31+j)*1.4-.45
            var spread = Vec3(cos(az), up, sin(az)).normalized()
            var out_dir = (a.pos-centre).normalized()
            var d = (spread*.7 + out_dir*.6 + a.normal*.3 + Vec3(0,.25,0)).normalized()
            var at = a.pos + spread*(reach*rnd(seed,900+i*31+j)) + out_dir*(reach*.3)
            sprig(leaves, at, d, leaf*(.7+.6*rnd(seed,300+i*31+j)), centre, radius, Float32(i+j))
    # Outer crown: sprigs on an irregular shell, so the silhouette is a full crown with the branches inside it.
    var shell = Int(1300*density*radius*radius/9)
    var rise = (height-trunk)*.5
    for k in range(shell):
        var y = 1 - 1.75*(Float32(k)+.5)/Float32(shell)
        var ring = sqrt(max(Float32(0), 1-y*y))
        var az = Float32(k)*2.39996
        var lump = .72 + .3*rnd(seed,5000+k//7) + .1*rnd(seed,7000+k)
        var out_dir = Vec3(cos(az)*ring, y, sin(az)*ring)
        var at = centre + Vec3(out_dir.x*radius, out_dir.y*rise, out_dir.z*radius)*lump
        var d = (out_dir + Vec3(0,.35,0) + Vec3(rnd(seed,9000+k)-.5, rnd(seed,11000+k)-.5, rnd(seed,13000+k)-.5)*.9).normalized()
        sprig(leaves, at, d, leaf*(.75+.6*rnd(seed,15000+k)), centre, radius, Float32(k))
    var bark = tree.mesh.copy()
    for i in range(len(bark.colors)):  # the generator bakes a dark bark colour; ours comes from the texture and tint
        bark.colors[i] = 255
    return bark^


def solid(data: List[UInt8]) raises -> NativeMesh:
    """Mesh written by the compiler: counts, then positions (mm), normals and colours per vertex, then indices."""
    var nv = word(data, 0) + 65536*word(data, 2)
    var ni = word(data, 4) + 65536*word(data, 6)
    if len(data) != 8 + nv*13 + ni*4:
        raise Error("Invalid compiled mesh")
    var m = MeshBuilder(roughness=.55, metallic=0)
    for i in range(nv):
        var k = 8 + i*13
        var c = UInt32(0xFF000000) + (UInt32(data[k+10]) << 16) + (UInt32(data[k+11]) << 8) + UInt32(data[k+12])
        var n = Vec3(Float32(Int(data[k+6])-128), Float32(Int(data[k+7])-128), Float32(Int(data[k+8])-128))
        _ = m.add_vertex(Vec3(short(data,k)*.001, short(data,k+2)*.001, short(data,k+4)*.001), n, 0, 0, c)
    var at = 8 + nv*13
    for i in range(0, ni, 3):
        var k = at + i*4
        m.add_tri(word(data,k)+65536*word(data,k+2), word(data,k+4)+65536*word(data,k+6), word(data,k+8)+65536*word(data,k+10))
    return m^.finish()


def place(x: Float32, y: Float32, z: Float32, yaw: Float32, sx: Float32, sy: Float32) -> Mat4:
    var m = Mat4()
    m.set(0, 0, cos(yaw)*sx)
    m.set(2, 0, -sin(yaw)*sx)
    m.set(1, 1, sy)
    m.set(0, 2, sin(yaw)*sx)
    m.set(2, 2, cos(yaw)*sx)
    m.set(0, 3, x)
    m.set(1, 3, y)
    m.set(2, 3, z)
    return m^


def tuft(cell: Int) -> NativeMesh:
    """Three crossed cards of one atlas cell; normals point up so the grass is lit like the ground it grows from."""
    var m = MeshBuilder(alpha_mode=1, double_sided=True)
    var u0 = Float32(cell%2)*.5
    var v0 = Float32(cell//2)*.5
    for k in range(3):
        var a = Float32(k)*1.0472 + Float32(cell)*.6
        var axis = Vec3(cos(a),0,sin(a))*.5
        var lean = Vec3(-sin(a),0,cos(a))*(.18*Float32(k-1))
        var i = m.mesh.vertex_count()
        var n = Vec3(0,1,0)
        _ = m.add_vertex(axis*-1, n, u0+.01, v0+.49, 0xFFD2D2D2)
        _ = m.add_vertex(axis, n, u0+.49, v0+.49, 0xFFD2D2D2)
        _ = m.add_vertex(axis+lean+Vec3(0,1,0), n, u0+.49, v0+.01)
        _ = m.add_vertex(axis*-1+lean+Vec3(0,1,0), n, u0+.01, v0+.01)
        m.add_quad(i,i+1,i+2,i+3)
    return m^.finish()


def bare(mut earth: MeshBuilder, g: Grid, origin: Vec3, px: Float32, pz: Float32, pr: Float32, shade: Float32, lift: Float32, seed: Int):
    """A patch of bare soil draped on the terrain: opaque core, irregular rim fading into the grass."""
    var sb = UInt32(max(0, min(255, Int(shade*255))))
    var rgb24 = (sb << 16) + (sb << 8) + sb
    var c0 = earth.mesh.vertex_count()
    var up = Vec3(0,1,0)
    _ = earth.add_vertex(Vec3(px, ground(g,px,pz)+.02+lift, pz)-origin, up, px*.6, pz*.6, UInt32(0xFF000000)+rgb24)
    comptime N = 18
    for ring in range(2):
        for k in range(N):
            var a = Float32(k)*6.28319/Float32(N)
            var rr = pr*(.9+.3*rnd(seed*31+7, k))*(Float32(.62) if ring == 0 else Float32(1.12))
            var qx = px + cos(a)*rr
            var qz = pz + sin(a)*rr
            var alpha = UInt32(0xFF000000) if ring == 0 else UInt32(0)
            _ = earth.add_vertex(Vec3(qx, ground(g,qx,qz)+.02+lift, qz)-origin, up, qx*.6, qz*.6, alpha+rgb24)
    for k in range(N):
        var k1 = (k+1)%N
        earth.add_tri(c0, c0+1+k1, c0+1+k)
        earth.add_tri(c0+1+k, c0+1+k1, c0+1+N+k1)
        earth.add_tri(c0+1+k, c0+1+N+k1, c0+1+N+k)


def main() raises:
    var root = env_value("FLINT_TWIN_WORLD")
    if root.byte_length() == 0:
        raise Error("Set FLINT_TWIN_WORLD to a compiled world folder")
    root += "/"
    var w = parse_json(read_bytes(root+"world.json"))
    var gj = w.object_get(w.root, "grid")
    var g = Grid(read_bytes(root+"heights.bin"), w.integer(w.object_get(gj,"nx")), w.integer(w.object_get(gj,"nz")),
        num(w,gj,"step",.5), num(w,gj,"x0",0), num(w,gj,"z0",0))
    if len(g.samples) != g.nx*g.nz*2:
        raise Error("Invalid elevation grid")
    var stage = Stage3D(w.text(w.object_get(w.root,"title")), width=1280, height=760, mood="")
    var sky = w.object_get(w.root, "sky")
    _ = stage.set_hdri(ASSETS+"sky.hdr", rotation_deg=num(w,sky,"rotation",0), intensity=num(w,sky,"intensity",1))
    stage.sun(azimuth_deg=num(w,sky,"sun_azimuth",140), elevation_deg=num(w,sky,"sun_elevation",52), intensity=num(w,sky,"sun_intensity",3))
    stage.set_environment_intensity(num(w,sky,"environment",1))
    stage.set_exposure(num(w,sky,"exposure",1))
    var start = w.object_get(w.root, "start")
    var sx = num(w,start,"x",0)
    var sz = num(w,start,"z",0)
    stage.set_camera(Vec3(sx, ground(g,sx,sz)+1.65, sz), Vec3(num(w,start,"look_x",0), ground(g,sx,sz)+1.2, num(w,start,"look_z",0)), fov_deg=62)

    # Terrain: measured elevation, ground-scale tiled material, low-frequency tint from the site's cover classes.
    var tint = read_bytes(root+"tint.bin")
    var land = MeshBuilder(roughness=1, metallic=0)
    var tile = num(w, w.root, "ground_tile", .4)
    for j in range(g.nz):
        for i in range(g.nx):
            var x = g.x0 + Float32(i)*g.step
            var z = g.z0 + Float32(j)*g.step
            var k = 3*(j*g.nx+i)
            var c = UInt32(0xFF000000) + (UInt32(tint[k]) << 16) + (UInt32(tint[k+1]) << 8) + UInt32(tint[k+2])
            var n = Vec3(elev(g,max(i-1,0),j)-elev(g,min(i+1,g.nx-1),j), g.step*2, elev(g,i,max(j-1,0))-elev(g,i,min(j+1,g.nz-1)))
            _ = land.add_vertex(Vec3(x, elev(g,i,j), z), n, x*tile, z*tile, c)
    for j in range(g.nz-1):
        for i in range(g.nx-1):
            var a = j*g.nx+i
            land.add_tri(a, a+g.nx, a+1)
            land.add_tri(a+g.nx+1, a+1, a+g.nx)
    var dry = mat_pbr(Vec3(1,1,1), roughness=1, albedo_tex=stage.load_texture(ASSETS+"ground_dry.jpg"), normal_tex=stage.load_texture(ASSETS+"ground_dry-normal.jpg", role="normal"))
    _ = stage.add(land^.finish(), dry, name="Terrain")

    # Bare soil where the evidence shows it: worn ground by the tanks and the pole. Planting basins belong to their trees.
    var soil = mat_pbr(rgb(w,w.root,"soil_tint",Vec3(1,1,1)), roughness=1, albedo_tex=stage.load_texture(ASSETS+"soil.jpg"), normal_tex=stage.load_texture(ASSETS+"soil-normal.jpg", role="normal"), opacity=.98)
    var patches = w.object_get(w.root, "patches")
    var earth = MeshBuilder(roughness=1, metallic=0)
    for p in range(w.array_size(patches)):
        var pj = w.at(patches, p)
        bare(earth, g, Vec3(0,0,0), num(w,pj,"x",0), num(w,pj,"z",0), num(w,pj,"r",.4), num(w,pj,"shade",1), num(w,pj,"lift",0), p)
    if w.array_size(patches) > 0:
        _ = stage.add(earth^.finish(), soil, cast_shadows=False, name="Bare soil")

    var bark = stage.load_texture(ASSETS+"bark.jpg")
    var bark_n = stage.load_texture(ASSETS+"bark-normal.jpg", role="normal")
    var citrus_leaf = stage.load_texture(ASSETS+"citrus-sprig.png")
    var broad_leaf = stage.load_texture(ASSETS+"broadleaf-sprig.png")

    var objects = w.object_get(w.root, "objects")
    for o in range(w.array_size(objects)):
        var oj = w.at(objects, o)
        var gen = w.text(w.object_get(oj, "gen"))
        var id = w.text(w.object_get(oj, "id"))
        var x = num(w,oj,"x",0)
        var z = num(w,oj,"z",0)
        var pos = Vec3(x, ground(g,x,z)+num(w,oj,"lift",0), z)
        if w.object_get(oj, "spare") >= 0:  # design library object: kept below ground until a design uses it
            pos = Vec3(0, -50, 0)
        var basin = num(w,oj,"basin",0)
        if basin > 0 and w.object_get(oj, "spare") < 0:
            var ring = MeshBuilder(roughness=1, metallic=0)
            bare(ring, g, pos, x, z, basin, num(w,oj,"basin_shade",.9), 0, Int(num(w,oj,"seed",1)))
            _ = stage.add(ring^.finish(), soil, pos=pos, cast_shadows=False, name=id+":basin")
        var yaw = num(w,oj,"yaw",0)
        var seed = Int(num(w,oj,"seed",1))
        var height = num(w,oj,"height",1)
        var radius = num(w,oj,"radius",.3)
        var leaf_tint = rgb(w,oj,"leaf_tint",Vec3(1,1,1))
        var wood_tint = rgb(w,oj,"wood_tint",Vec3(.6,.55,.42))
        if gen == "sapling" or gen == "canopy" or gen == "plant":
            var wood = MeshBuilder(roughness=.85, metallic=0)
            var leaves = MeshBuilder(roughness=.5, metallic=0, alpha_mode=1, double_sided=True)
            var group = stage.group(name=id, pos=pos, rot_deg=Vec3(0,yaw,0))
            var tex = citrus_leaf
            if gen == "sapling":
                sapling(wood, leaves, height, radius, num(w,oj,"density",1), num(w,oj,"leaf",.22), seed)
                _ = stage.add(wood^.finish(), mat_pbr(wood_tint, roughness=.85, albedo_tex=bark, normal_tex=bark_n), parent=group, name=id+":wood")
            elif gen == "canopy":
                tex = broad_leaf
                var trunk = canopy(leaves, height, radius, num(w,oj,"trunk",height*.3), num(w,oj,"density",1), num(w,oj,"leaf",.6), seed)
                _ = stage.add(trunk, mat_pbr(wood_tint, roughness=.9, albedo_tex=bark, normal_tex=bark_n), parent=group, name=id+":wood")
            else:
                tex = broad_leaf
                low_plant(leaves, height, radius, seed)
            var lm = mat_pbr(leaf_tint, roughness=.72, albedo_tex=tex)
            lm.asset.alpha_cutoff = .4
            var foliage = leaves^.finish()
            foliage.alpha_cutoff = .4
            _ = stage.add(foliage, lm, parent=group, name=id+":leaves")
        elif gen == "solid":
            var group = stage.group(name=id, pos=pos, rot_deg=Vec3(0,yaw,0))
            var parts = w.object_get(oj, "meshes")
            for p in range(w.array_size(parts)):
                var pj = w.at(parts, p)
                var mesh = solid(read_bytes(root+w.text(w.object_get(pj,"file"))))
                _ = stage.add(mesh, mat_pbr(Vec3(1,1,1), roughness=num(w,pj,"roughness",.5), metallic=num(w,pj,"metallic",0)), parent=group, name=id+":"+String(p))
        elif gen == "line":
            var pts = List[Vec3]()
            var path = w.object_get(oj, "path")
            for i in range(0, w.array_size(path), 2):
                var px = Float32(w.number(w.at(path,i)))
                var pz = Float32(w.number(w.at(path,i+1)))
                pts.append(Vec3(px, ground(g,px,pz)+radius, pz))
            var tube = MeshBuilder(roughness=.6, metallic=0)
            limb(tube, pts, radius, radius, 6)
            _ = stage.add(tube^.finish(), mat_pbr(rgb(w,oj,"color",Vec3(.1,.2,.6)), roughness=.55), name=id)
        else:
            raise Error("Unknown generator: "+gen)

    # Ground cover: instanced tufts and stones placed by the compiler from the cover classes.
    var tufts_tex = stage.load_texture(ASSETS+"tufts.png")
    var layers = w.object_get(w.root, "scatter")
    for l in range(w.array_size(layers)):
        var lj = w.at(layers, l)
        var kind = w.text(w.object_get(lj, "kind"))
        var data = read_bytes(root+w.text(w.object_get(lj, "file")))
        var mats = List[Mat4]()
        for i in range(0, len(data), 10):
            var px = short(data,i)*.01
            var pz = short(data,i+2)*.01
            var sc = Float32(word(data,i+4))*.001
            var sy = Float32(word(data,i+6))*.001
            mats.append(place(px, ground(g,px,pz)-.01, pz, Float32(word(data,i+8))*.0001, sc, sy))
        if len(mats) == 0:
            continue
        if kind == "tuft":
            var tm = mat_pbr(rgb(w,lj,"color",Vec3(.7,.6,.4)), roughness=.9, albedo_tex=tufts_tex)
            tm.asset.alpha_cutoff = .35
            var proto = tuft(Int(num(w,lj,"cell",0)))
            proto.alpha_cutoff = .35
            _ = stage.instances(proto, tm, mats, cast_shadows=False)
        else:
            var sm = MeshBuilder(roughness=.9, metallic=0)
            sm.add_ellipsoid(Vec3(0,.3,0), Vec3(.5,.34,.42))
            _ = stage.instances(sm^.finish(), mat_pbr(rgb(w,lj,"color",Vec3(.45,.4,.36)), roughness=.95), mats)
    # Marker the editor moves under the selected object.
    var mark = MeshBuilder(roughness=.6, metallic=0)
    for k in range(48):
        var a0 = Float32(k)*.1309
        var a1 = Float32(k+1)*.1309
        var i = mark.mesh.vertex_count()
        _ = mark.add_vertex(Vec3(cos(a0),0,sin(a0)), Vec3(0,1,0), 0, 0)
        _ = mark.add_vertex(Vec3(cos(a1),0,sin(a1)), Vec3(0,1,0), 0, 0)
        _ = mark.add_vertex(Vec3(cos(a1)*1.08,0,sin(a1)*1.08), Vec3(0,1,0), 0, 0)
        _ = mark.add_vertex(Vec3(cos(a0)*1.08,0,sin(a0)*1.08), Vec3(0,1,0), 0, 0)
        mark.add_quad(i,i+3,i+2,i+1)
    _ = stage.add(mark^.finish(), mat_pbr(Vec3(1.6,.75,.05), roughness=.6), pos=Vec3(0,-50,0), cast_shadows=False, name="Selection ring")
    stage.run()
