"""Pressed panels, glazing, lamps and right-hand-drive cabin of the double cab."""
from std.math import cos, sin, sqrt, max, min
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import box, cylinder, extrude, sphere, torus
from flint.procedural.textures import mat_pbr
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D

from body_finishes import Tile, cloth, display_plate, enamel, glazing, moulded_grain, optics

comptime PI: Float32 = 3.14159265


def piece(mut s: Stage3D, group: Int, name: String, mesh: NativeMesh, mat: StageMaterial,
          pos: Vec3 = Vec3(), rot: Vec3 = Vec3(), scale: Vec3 = Vec3(1,1,1)):
    _ = s.add(mesh,mat,parent=group,name=name,pos=pos,rot_deg=rot,scale=scale)


def plate(mut s: Stage3D, group: Int, name: String, mat: StageMaterial, pos: Vec3, size: Vec3,
          bevel: Float32 = 0.01, rot: Vec3 = Vec3()):
    piece(s,group,name,box(size.x,size.y,size.z,bevel=bevel),mat,pos,rot)


def registration_plate(mut s: Stage3D, group: Int, name: String, tint: Vec3, texture: Int,
                       pos: Vec3, size: Vec3):
    var mesh=box(size.x,size.y,size.z,bevel=.004)
    # Flint is left-handed. Lettering on the forward (+Z) face runs toward -X.
    var direction=Float32(-1) if pos.z>0 else Float32(1)
    for i in range(mesh.vertex_count()):
        mesh.texcoords[2*i]=.5+direction*mesh.positions[3*i]/size.x
        mesh.texcoords[2*i+1]=.5-mesh.positions[3*i+1]/size.y
    piece(s,group,name,mesh,mat_pbr(tint,roughness=.36,albedo_tex=texture),pos)


def quad(mut m: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3, outwards: Vec3):
    var n = (b-a).cross(c-a).normalized()
    if n.dot(outwards)<0:
        n = n * Float32(-1)
    var i = m.add_vertex(a,n,0,0)
    _ = m.add_vertex(b,n,1,0)
    _ = m.add_vertex(c,n,1,1)
    _ = m.add_vertex(d,n,0,1)
    m.add_quad(i,i+1,i+2,i+3)


def bar(mut s: Stage3D, group: Int, name: String, mat: StageMaterial, a: Vec3, b: Vec3, r: Float32):
    var center = (a+b)*Float32(.5)
    var m = MeshBuilder()
    m.add_cylinder(a-center,b-center,r,r,12)
    piece(s,group,name,m^.finish(),mat,center)


def made(mut s: Stage3D, group: Int, name: String, mat: StageMaterial, var mesh: NativeMesh):
    # Give drawn-in-place stampings an object origin at the part, useful for inspection.
    mesh.ensure_bounds()
    var origin = mesh.bounds_center
    for i in range(mesh.vertex_count()):
        mesh.positions[3*i] -= origin.x
        mesh.positions[3*i+1] -= origin.y
        mesh.positions[3*i+2] -= origin.z
    mesh.bounds_verts = -1
    piece(s,group,name,mesh,mat,origin)


def skin(mut s: Stage3D, group: Int, name: String, mat: StageMaterial,
         a: Vec3, b: Vec3, c: Vec3, d: Vec3, n: Vec3):
    var m = MeshBuilder()
    quad(m,a,b,c,d,n)
    made(s,group,name,mat,m^.finish())


def stamping(side: Float32, rear_z: Float32, front_z: Float32, rear_h: Float32,
             front_h: Float32, axle: Float32, top_x: Float32) -> NativeMesh:
    # Fold five longitudinal creases into a double-skinned panel. The lower hem
    # is trimmed to a circular opening wherever it crosses a wheel.
    var m = MeshBuilder()
    comptime STATIONS = 54
    var outline: List[Vec2] = [Vec2(-.034,0),Vec2(.004,.12),Vec2(.012,.56),
        Vec2(.020,.80),Vec2(.009,.94),Vec2(-.018,1),Vec2(-.10,.997),
        Vec2(-.10,0)]
    for i in range(STATIONS+1):
        var u = Float32(i)/STATIONS
        var z = rear_z + u*(front_z-rear_z)
        var dist = abs(z-axle)
        var low: Float32 = .515
        if dist < .446:
            low = max(low,.36+.46*sqrt(max(Float32(0),1-(dist/.446)*(dist/.446))))
        var high = rear_h + u*(front_h-rear_h)
        var taper = max(Float32(0),z-1.95)*.22 + max(Float32(0),-2.55-z)*.09
        for j in range(len(outline)):
            var q = outline[j]
            var normal = Vec3(side,0,0)
            if j == 0:
                normal = Vec3(side*.55,-.8,0)
            elif j == 1:
                normal = Vec3(side,-.25,0)
            elif j == 3:
                normal = Vec3(side,.12,0)
            elif j == 4:
                normal = Vec3(side,.46,0)
            elif j == 5 or j == 6:
                normal = Vec3(side*.27,1,0)
            elif j == 7:
                normal = Vec3(-side,0,0)
            var p = Vec3(side*(top_x+q.x-taper),low+(high-low)*q.y,z)
            var idx = m.add_vertex(p,normal,Float32(j)/8,u)
            if i>0 and j>0:
                m.add_quad(idx-9,idx-8,idx,idx-1)
        if i>0:
            var first = i*8
            m.add_quad(first-1,first-8,first,first+7)
    for end in range(2):
        var start = end*STATIONS*8
        var normal = Vec3(0,0,Float32(2*end-1))
        var center=Vec3()
        for j in range(8):
            center = center + m.vertex_pos(start+j)
        var mid=m.add_vertex(center*(Float32(1)/8),normal,.5,.5)
        for j in range(8):
            _ = m.add_vertex(m.vertex_pos(start+j),normal,Float32(j)/8,0)
        for j in range(8):
            m.add_tri(mid,mid+1+j,mid+1+(j+1)%8)
    return m^.finish()


def arch(side: Float32, axle: Float32, inner: Bool) -> NativeMesh:
    var m = MeshBuilder()
    for i in range(45):
        var a = .33+(PI-.66)*Float32(i)/44
        for j in range(4):
            var r: Float32 = .447
            var width: Float32 = .876
            if inner:
                if j>=2:
                    width = .644
                if j==1 or j==2:
                    r = .438
            else:
                if j==1 or j==2:
                    r = .495
                if j==1 or j==0:
                    width = .916
            var p = Vec3(width*side,.36+sin(a)*r,axle+cos(a)*r)
            var n = Vec3(side,.48*sin(a),.48*cos(a))
            if inner:
                n = Vec3(0,-sin(a),-cos(a))
            var idx = m.add_vertex(p,n,Float32(j)/3,Float32(i)/44)
            if i>0 and j>0:
                m.add_quad(idx-5,idx-4,idx,idx-1)
        if i>0:
            var first = i*4
            m.add_quad(first-1,first-4,first,first+3)
    return m^.finish()


def crown(stations: List[Vec3], drop: Float32, depth: Float32) -> NativeMesh:
    # Each station stores half-width, height along the central spine, and Z.
    var m = MeshBuilder()
    for i in range(len(stations)):
        var p = stations[i]
        for j in range(13):
            var x = Float32(j-6)/6
            var v = Vec3(x*p.x,p.y-drop*x*x,p.z)
            var idx = m.add_vertex(v,Vec3(.2*x,1,0),Float32(j)/12,Float32(i)/Float32(len(stations)-1))
            if j>0 and i>0:
                m.add_quad(idx-14,idx-13,idx,idx-1)
    for i in range(len(stations)-1):
        var a=stations[i]
        var b=stations[i+1]
        for sign in range(2):
            var side=Float32(2*sign-1)
            var v = Vec3(side*a.x,a.y-drop,a.z)
            var w = Vec3(side*b.x,b.y-drop,b.z)
            quad(m,v,w,w-Vec3(0,depth,0),v-Vec3(0,depth,0),Vec3(side,0,0))
    for i in range(2):
        var a = stations[0 if i==0 else len(stations)-1]
        for j in range(12):
            var x = Float32(j-6)/6
            var xx = Float32(j-5)/6
            var p=Vec3(x*a.x,a.y-drop*x*x,a.z)
            var q=Vec3(xx*a.x,a.y-drop*xx*xx,a.z)
            quad(m,p,q,q-Vec3(0,depth,0),p-Vec3(0,depth,0),Vec3(0,0,Float32(i*2-1)))
    return m^.finish()


def cab_window_x(y: Float32) -> Float32:
    return .841-(y-1.18)*.208


def side_skin(mut s: Stage3D, group: Int, name: String, mat: StageMaterial, side: Float32,
              ay: Float32, az: Float32, by: Float32, bz: Float32,
              cy: Float32, cz: Float32, dy: Float32, dz: Float32, outset: Float32 = 0):
    skin(s,group,name,mat,
        Vec3(side*(cab_window_x(ay)+outset),ay,az),Vec3(side*(cab_window_x(by)+outset),by,bz),
        Vec3(side*(cab_window_x(cy)+outset),cy,cz),Vec3(side*(cab_window_x(dy)+outset),dy,dz),Vec3(side,0,0))


def escutcheon(side: Float32) -> NativeMesh:
    # The swept-back headlamp extends from the grille to the corner of the wing.
    var m = MeshBuilder()
    var xs: List[Float32] = [.442,.515,.634,.743,.802,.837,.852]
    var top: List[Float32] = [1.018,1.036,1.052,1.063,1.076,1.083,1.072]
    var low: List[Float32] = [.884,.87,.87,.888,.921,.957,1.01]
    var zs: List[Float32] = [2.314,2.309,2.297,2.276,2.243,2.177,2.086]
    for i in range(len(xs)):
        for row in range(3):
            var v = Float32(row)*.5
            var p = Vec3(side*xs[i],low[i]*(1-v)+top[i]*v,zs[i]+.013*sin(v*PI))
            var idx = m.add_vertex(p,Vec3(side*.13*Float32(i),.09,1),Float32(i)/6,v)
            if i>0 and row>0:
                m.add_quad(idx-4,idx-3,idx,idx-1)
    return m^.finish()


def wing_apron(side: Float32) -> NativeMesh:
    # The apron meets the inboard wheel liner and flares out under the wing.
    var m=MeshBuilder()
    for i in range(33):
        var u=Float32(i)/32
        var z= .980+1.20*u
        var dist=(z-1.5425)/.447
        var sill=max(Float32(.54),.36+.447*sqrt(max(Float32(0),1-dist*dist)))
        var top=1.203-.185*u
        var outer= .770-.050*max(Float32(0),(u-.80)/.20)
        var row: List[Vec3]=[Vec3(side*.644,sill,z),Vec3(side*.655,sill+.035,z),
            Vec3(side*.693,top-.088,z),Vec3(side*(outer-.055),top-.020,z),
            Vec3(side*outer,top,z)]
        for j in range(len(row)):
            var n=Vec3(-side,.15,0) if j<3 else Vec3(-side*.40,1,0)
            var idx=m.add_vertex(row[j],n,Float32(j)/4,u)
            if i>0 and j>0:
                m.add_quad(idx-6,idx-5,idx,idx-1)
    return m^.finish()


def pressed_rib(mut m: MeshBuilder, a: Vec3, b: Vec3, width: Float32):
    # A shallow hat-section stiffener for the bonnet skin and the wing mounting flange.
    var edge=Vec3(b.z-a.z,0,a.x-b.x).normalized()*(width*.5)
    var fold=edge*Float32(.57)
    var drop=Vec3(0,.016,0)
    quad(m,a-edge,b-edge,b-fold-drop,a-fold-drop,edge*Float32(-1))
    quad(m,a-fold-drop,b-fold-drop,b+fold-drop,a+fold-drop,Vec3(0,-1,0))
    quad(m,a+fold-drop,b+fold-drop,b+edge,a+edge,edge)


def add_engine_compartment(mut s: Stage3D, body: Int, bonnet: Int, rubber: StageMaterial,
                          chrome: StageMaterial):
    var bay=s.group("Engine compartment structure",parent=body)
    var primer=mat_pbr(Vec3(.29,.38,.42),roughness=.44,metallic=.32)
    var zinc=mat_pbr(Vec3(.36,.40,.40),roughness=.48,metallic=.70)
    var ribs=MeshBuilder()
    for i in range(2):
        var side=Float32(2*i-1)
        var label=String("Right ") if i==0 else String("Left ")
        made(s,bay,label+"inner wing apron",primer,wing_apron(side))
        var rail=MeshBuilder()
        var p=Vec3(side*.747,1.207,.984)
        var q=Vec3(side*.740,1.048,1.991)
        var r=Vec3(side*.696,1.024,2.168)
        pressed_rib(rail,p,q,.047)
        pressed_rib(rail,q,r,.047)
        made(s,bay,label+"wing mounting rail",zinc,rail^.finish())
        plate(s,bay,label+"radiator support upright",primer,Vec3(side*.386,.866,2.161),
              Vec3(.046,.370,.055),.007)
        var a=Vec3(side*.655,1.238,1.035)
        var b=Vec3(side*.728,1.183,1.682)
        var c=Vec3(side*.586,1.103,2.169)
        pressed_rib(ribs,a,b,.062)
        pressed_rib(ribs,b,c,.062)
        pressed_rib(ribs,a,Vec3(side*.294,1.200,1.702),.054)
        pressed_rib(ribs,Vec3(side*.294,1.200,1.702),Vec3(side*.064,1.117,2.193),.054)
    pressed_rib(ribs,Vec3(-.655,1.238,1.035),Vec3(.655,1.238,1.035),.050)
    pressed_rib(ribs,Vec3(-.586,1.103,2.169),Vec3(.586,1.103,2.169),.050)
    made(s,bonnet,"Bonnet inner reinforcement",primer,ribs^.finish())

    var striker=MeshBuilder()
    striker.add_beveled_box(Vec3(0,1.111,2.215),Vec3(.039,.006,.024),.002)
    for side in range(2):
        var x=Float32(2*side-1)*.023
        striker.add_cylinder(Vec3(x,1.111,2.215),Vec3(x,1.048,2.215),.005,.005,10)
    striker.add_cylinder(Vec3(-.027,1.048,2.215),Vec3(.027,1.048,2.215),.005,.005,10)
    made(s,bonnet,"Bonnet latch striker",chrome,striker^.finish())

    plate(s,bay,"Radiator upper tie bar",primer,Vec3(0,1.036,2.166),Vec3(1.442,.032,.082),.007)
    plate(s,bay,"Radiator lower support",primer,Vec3(0,.683,2.159),Vec3(.825,.036,.061),.006)
    var latch=MeshBuilder()
    latch.add_beveled_box(Vec3(0,1.015,2.207),Vec3(.049,.021,.015),.003)
    latch.add_cylinder(Vec3(-.028,1.028,2.211),Vec3(.007,1.056,2.211),.008,.008,10)
    made(s,bay,"Bonnet latch",zinc,latch^.finish())

    # The carriers bridge the inner wing and support the bottom of each housing.
    var tray=MeshBuilder()
    tray.add_beveled_box(Vec3(-.527,.938,1.724),Vec3(.154,.006,.099),.003)
    for i in range(2):
        var end=Float32(2*i-1)
        tray.add_beveled_box(Vec3(-.490,.948,1.724+end*.096),Vec3(.120,.009,.005),.002)
    made(s,bay,"Starter battery tray",rubber,tray^.finish())
    var bracket=MeshBuilder()
    for i in range(2):
        var z=1.530+Float32(2*i-1)*.058
        bracket.add_beveled_box(Vec3(.561,.934,z),Vec3(.105,.008,.014),.003)
    bracket.add_beveled_box(Vec3(.657,.947,1.530),Vec3(.010,.021,.075),.003)
    made(s,bay,"Air cleaner support bracket",zinc,bracket^.finish())


def add_front(mut s: Stage3D, body: Int, lamps: Int, paint: StageMaterial,
              rubber: StageMaterial, chrome: StageMaterial, lens_tile: Tile, plate_map: Int):
    var z: List[Vec3] = [Vec3(.797,1.274,.974),Vec3(.839,1.253,1.16),Vec3(.852,1.213,1.73),
        Vec3(.831,1.168,2.01),Vec3(.779,1.126,2.19),Vec3(.69,1.099,2.291)]
    var bonnet=s.group("Bonnet assembly",parent=body)
    made(s,bonnet,"Bonnet",paint,crown(z,.032,.043))
    add_engine_compartment(s,body,bonnet,rubber,chrome)
    # The wing carries the outer edge of the bonnet. A thin shutline remains between the panels.
    for i in range(2):
        var side=Float32(i*2-1)
        var label=String("Right ") if i==0 else String("Left ")
        made(s,body,label+"front wing",paint,stamping(side,.974,2.264,1.238,1.035,1.5425,.866))
        made(s,body,label+"front wheel arch moulding",paint,arch(side,1.5425,False))
        made(s,body,label+"front wheel arch liner",rubber,arch(side,1.5425,True))
        var lens=lens_tile.finish(Vec3(.77,.84,.87),.12,.33,opacity=.48)
        var reflector=lens_tile.finish(Vec3(.88,.93,.96),.15,.83)
        var bezel=escutcheon(side)
        piece(s,lamps,label+"headlamp backing",bezel,reflector,Vec3(0,0,-.018))
        made(s,lamps,label+"headlamp lens",lens,bezel^)
        piece(s,lamps,label+"headlamp reflector",sphere(1,20),reflector,Vec3(side*.602,.965,2.286),Vec3(),Vec3(.141,.073,.035))
        piece(s,lamps,label+"front indicator",sphere(1,18),lens_tile.finish(Vec3(.94,.33,.036),.17,.17),
              Vec3(side*.784,.994,2.237),Vec3(),Vec3(.048,.058,.033))
        piece(s,lamps,label+"wing repeater",sphere(1,14),lens_tile.finish(Vec3(.85,.37,.07),.19,.10),Vec3(side*.889,1.060,1.055),
              Vec3(),Vec3(.018,.029,.049))
    var grille: List[Vec2] = [Vec2(-.495,1.034),Vec2(.495,1.034),Vec2(.422,.840),Vec2(.337,.812),
                              Vec2(-.337,.812),Vec2(-.422,.840)]
    piece(s,body,"Radiator grille surround",extrude(grille,.045,bevel=.011),chrome,Vec3(0,0,2.301))
    var inner: List[Vec2] = [Vec2(-.461,1.013),Vec2(.461,1.013),Vec2(.395,.860),Vec2(.320,.841),
                             Vec2(-.320,.841),Vec2(-.395,.860)]
    piece(s,body,"Radiator grille insert",extrude(inner,.011,bevel=.004),rubber,Vec3(0,0,2.327))
    for j in range(3):
        plate(s,body,"Grille blade "+String(j+1),chrome,Vec3(0,.873+Float32(j)*.06,2.337),Vec3(.740+.054*Float32(j),.020,.024),.007)
    var oval=torus(.063,.007,32,8)
    piece(s,body,"Grille oval badge",oval,chrome,Vec3(0,.948,2.365),Vec3(90,0,0),Vec3(1.18,1,.74))
    piece(s,body,"Badge centre stroke",oval,chrome,Vec3(0,.948,2.369),Vec3(90,0,0),Vec3(.35,.6,.66))
    piece(s,body,"Badge cross stroke",oval,chrome,Vec3(0,.965,2.368),Vec3(90,0,0),Vec3(.74,.6,.29))
    var bumper: List[Vec3] = [Vec3(.856,.865,2.11),Vec3(.85,.866,2.238),
                                Vec3(.801,.855,2.339),Vec3(.705,.824,2.418)]
    made(s,body,"Front bumper cover",paint,crown(bumper,.025,.168))
    var apron: List[Vec3] = [Vec3(.831,.724,2.168),Vec3(.819,.713,2.29),Vec3(.725,.696,2.381)]
    made(s,body,"Front lower valance",paint,crown(apron,.022,.109))
    plate(s,body,"Lower radiator intake",rubber,Vec3(0,.680,2.417),Vec3(.697,.077,.015),.020)
    registration_plate(s,body,"Front registration plate",Vec3(.89,.88,.79),plate_map,Vec3(0,.772,2.426),Vec3(.414,.083,.012))
    for i in range(2):
        var side=Float32(2*i-1)
        var lbl=String("Right ") if i==0 else String("Left ")
        piece(s,lamps,lbl+"fog lamp recess",sphere(1,16),rubber,Vec3(side*.643,.720,2.362),Vec3(),Vec3(.10,.07,.053))
        piece(s,lamps,lbl+"fog lamp",sphere(1,16),lens_tile.finish(Vec3(.69,.76,.8),.17,.55),
              Vec3(side*.648,.721,2.402),Vec3(),Vec3(.056,.046,.018))


def add_cab(mut s: Stage3D, body: Int, glass: Int, lamps: Int, paint: StageMaterial,
            rubber: StageMaterial, chrome: StageMaterial):
    var tint = glazing(s,False)
    var backlight = glazing(s,True)
    var roof: List[Vec3] = [Vec3(.659,1.755,-1.03),Vec3(.704,1.797,-.94),
        Vec3(.723,1.81,-.46),Vec3(.724,1.807,.23),Vec3(.693,1.778,.397),Vec3(.671,1.747,.473)]
    made(s,body,"Cab roof panel",paint,crown(roof,.033,.034))
    var a=Vec3(-.798,1.237,.991)
    var b=Vec3(.798,1.237,.991)
    var c=Vec3(.675,1.714,.460)
    var d=Vec3(-.675,1.714,.460)
    # A softly curved windshield carries a narrow frit and two separate wipers.
    var wind=MeshBuilder()
    for i in range(17):
        var u=Float32(i-8)/8
        var bulge=(1-u*u)*.056
        var lo=Vec3(u*.802,1.242, .973+bulge)
        var hi=Vec3(u*.679,1.721,.465+bulge*.35)
        var idx=wind.add_vertex(lo,Vec3(.13*u,.63,.78),Float32(i)/16,0)
        _=wind.add_vertex(hi,Vec3(.13*u,.63,.78),Float32(i)/16,1)
        if i>0:
            wind.add_quad(idx-2,idx,idx+1,idx-1)
    made(s,glass,"Windscreen",tint,wind^.finish())
    bar(s,body,"Windscreen upper seal",rubber,d,c,.011)
    bar(s,body,"Windscreen top header",paint,Vec3(-.684,1.729,.461),Vec3(.684,1.729,.461),.021)
    skin(s,body,"Windscreen cowl",rubber,Vec3(-.828,1.229,1.094),Vec3(.828,1.229,1.094),b,a,Vec3(0,1,.4))
    skin(s,glass,"Rear cab window",backlight,Vec3(-.79,1.264,-1.102),Vec3(.79,1.264,-1.102),
         Vec3(.678,1.705,-1.001),Vec3(-.678,1.705,-1.001),Vec3(0,0,-1))
    plate(s,body,"Cab back panel",paint,Vec3(0,.944,-1.070),Vec3(1.615,.632,.088),.029)
    plate(s,body,"Cab floor pan",paint,Vec3(0,.579,-.009),Vec3(1.628,.100,2.02),.027)
    plate(s,body,"Engine bay bulkhead",paint,Vec3(0,.893,.954),Vec3(1.635,.614,.054),.018)
    for i in range(2):
        var side=Float32(2*i-1)
        var lbl=String("Right ") if i==0 else String("Left ")
        var suffix=String("R") if i==0 else String("L")
        var front_door=s.group("Door F"+suffix+" assembly",parent=body)
        var rear_door=s.group("Door R"+suffix+" assembly",parent=body)
        var front_glass=s.group("Door F"+suffix+" assembly",parent=glass)
        var rear_glass=s.group("Door R"+suffix+" assembly",parent=glass)
        made(s,front_door,lbl+"front door",paint,stamping(side,.012,.957,1.190,1.242,10,.858))
        made(s,rear_door,lbl+"rear door",paint,stamping(side,-.953,-.002,1.196,1.190,10,.858))
        made(s,body,lbl+"cab rear corner",paint,stamping(side,-1.105,-.968,1.217,1.196,10,.852))
        side_skin(s,body,lbl+"A-pillar",paint,side,1.234,1.002,1.245,.897,1.734,.348,1.747,.475)
        side_skin(s,body,lbl+"B-pillar",rubber,side,1.185,-.047,1.185,.046,1.755,.026,1.756,-.055)
        side_skin(s,body,lbl+"C-pillar",paint,side,1.178,-1.103,1.194,-.882,1.725,-.787,1.753,-1.009)
        side_skin(s,body,lbl+"roof rail",paint,side,1.702,-.866,1.735,.358,1.759,.405,1.763,-.967)
        side_skin(s,front_glass,lbl+"front door glass",tint,side,1.199,.054,1.242,.897,1.731,.351,1.737,.029)
        side_skin(s,rear_glass,lbl+"rear door glass",tint,side,1.205,-.889,1.190,-.052,1.739,-.059,1.715,-.795)
        bar(s,front_door,lbl+"front window waist seal",rubber,Vec3(side*.851,1.199,.045),Vec3(side*.841,1.241,.911),.010)
        bar(s,rear_door,lbl+"rear window waist seal",rubber,Vec3(side*.846,1.202,-.945),Vec3(side*.851,1.191,-.045),.010)
        plate(s,body,lbl+"rocker sill",paint,Vec3(side*.846,.509,-.014),Vec3(.110,.065,1.96),.025)
        plate(s,body,lbl+"side step",chrome,Vec3(side*.910,.437,-.03),Vec3(.135,.061,1.83),.025)
        plate(s,body,lbl+"running board tread",rubber,Vec3(side*.928,.470,-.03),Vec3(.102,.015,1.72),.004)
        plate(s,front_door,lbl+"front door handle",chrome,Vec3(side*.889,1.119,.174),Vec3(.057,.041,.147),.018)
        plate(s,rear_door,lbl+"rear door handle",chrome,Vec3(side*.889,1.123,-.801),Vec3(.057,.041,.147),.018)
        bar(s,front_door,lbl+"mirror stalk",rubber,Vec3(side*.828,1.257,.837),Vec3(side*.939,1.288,.807),.026)
        plate(s,front_door,lbl+"mirror housing",paint,Vec3(side*.989,1.309,.808),Vec3(.174,.129,.108),.043)
        plate(s,front_glass,lbl+"mirror glass",chrome,Vec3(side*.987,1.311,.754),Vec3(.144,.098,.016),.013)
        var x=side*.404
        bar(s,body,lbl+"windscreen wiper arm",rubber,Vec3(x+.13,1.255,1.026),Vec3(x-.073,1.288,.984),.010)
        bar(s,body,lbl+"windscreen wiper blade",rubber,Vec3(x-.25,1.301,.962),Vec3(x+.184,1.271,1.008),.011)
    plate(s,lamps,"High-mounted stop lamp",mat_pbr(Vec3(.57,.018,.01),roughness=.20),
          Vec3(0,1.718,-1.021),Vec3(.248,.039,.027),.009)


def cargo_wheelhouse(side: Float32) -> NativeMesh:
    # The liner's smooth inboard shoulder rises through the bed floor. Its
    # outboard edge ends inside the side stamping, open towards the road wheel.
    var m=MeshBuilder()
    var stations: List[Vec2]=[Vec2(.559,.005),Vec2(.570,.061),Vec2(.611,.097),
                              Vec2(.671,.110),Vec2(.837,.110)]
    for j in range(len(stations)):
        var x=stations[j].x
        var rise=stations[j].y
        for i in range(33):
            var a=PI*Float32(i)/32
            var n=Vec3(-side*Float32(.90 if j<2 else .08),sin(a),cos(a)).normalized()
            var idx=m.add_vertex(Vec3(side*x,.799+rise*sin(a),-1.547+.418*cos(a)),n,
                                 Float32(j)/Float32(len(stations)-1),Float32(i)/32)
            if j>0 and i>0:
                m.add_quad(idx-34,idx-33,idx,idx-1)
    return m^.finish()


def add_bed(mut s: Stage3D, bed: Int, lamps: Int, body: Int, paint: StageMaterial,
            rubber: StageMaterial, chrome: StageMaterial, grain: Tile, lens_tile: Tile, plate_map: Int):
    var bedliner=grain.finish(Vec3(.082,.089,.095),.83,repeats=7)
    plate(s,bed,"Bed floor stamping",paint,Vec3(0,.752,-1.935),Vec3(1.700,.080,1.588),.018)
    plate(s,bed,"Bed floor liner",bedliner,Vec3(0,.804,-1.933),Vec3(1.660,.029,1.555))
    var ribs=MeshBuilder()
    for j in range(15):
        var x=Float32(j-7)*.107
        ribs.add_cylinder(Vec3(x,.815,-2.686),Vec3(x,.815,-1.183),.014,.014,8)
    made(s,bed,"Bed liner longitudinal ribs",bedliner,ribs^.finish())
    plate(s,bed,"Bed front panel",paint,Vec3(0,.982,-1.150),Vec3(1.690,.451,.074),.024)
    plate(s,bed,"Bed front liner",bedliner,Vec3(0,.982,-1.193),Vec3(1.596,.413,.022))
    var gate = s.group("Tailgate assembly",parent=bed)
    plate(s,gate,"Tailgate",paint,Vec3(0,.950,-2.729),Vec3(1.657,.445,.078),.025)
    plate(s,gate,"Tailgate inner liner",bedliner,Vec3(0,.970,-2.684),Vec3(1.547,.395,.020))
    plate(s,gate,"Tailgate top protector",rubber,Vec3(0,1.178,-2.725),Vec3(1.669,.031,.098))
    plate(s,gate,"Tailgate release handle",rubber,Vec3(0,1.066,-2.773),Vec3(.206,.067,.028),.013)
    plate(s,body,"Rear step bumper",chrome,Vec3(0,.583,-2.738),Vec3(1.715,.149,.182),.044)
    plate(s,body,"Rear bumper tread",rubber,Vec3(0,.656,-2.776),Vec3(1.621,.031,.114),.011)
    registration_plate(s,body,"Rear registration plate",Vec3(.95,.64,.055),plate_map,Vec3(0,.588,-2.833),Vec3(.41,.094,.011))
    for i in range(2):
        var side=Float32(2*i-1)
        var lbl=String("Right ") if i==0 else String("Left ")
        made(s,bed,lbl+"bed side",paint,stamping(side,-2.729,-1.132,1.182,1.200,-1.5425,.869))
        made(s,bed,lbl+"rear wheel arch moulding",paint,arch(side,-1.5425,False))
        made(s,bed,lbl+"rear wheel arch liner",rubber,arch(side,-1.5425,True))
        plate(s,bed,lbl+"bed rail cap",rubber,Vec3(side*.826,1.202,-1.927),Vec3(.101,.022,1.590),.009)
        made(s,bed,lbl+"wheelhouse tub",bedliner,cargo_wheelhouse(side))
        for j in range(2):
            bar(s,bed,lbl+"load tie-down "+String(j+1),chrome,Vec3(side*.779,1.113,-1.23-Float32(j)*1.35),
                Vec3(side*.779,1.075,-1.27-Float32(j)*1.35),.012)
        plate(s,lamps,lbl+"tail lamp housing",rubber,Vec3(side*.799,.993,-2.726),Vec3(.144,.362,.100),.036)
        plate(s,lamps,lbl+"brake lamp",lens_tile.finish(Vec3(.72,.017,.013),.15,.13),Vec3(side*.802,1.066,-2.773),
              Vec3(.136,.191,.035),.014)
        plate(s,lamps,lbl+"reverse lamp",lens_tile.finish(Vec3(.85,.85,.79),.18,.16),Vec3(side*.802,.944,-2.778),
              Vec3(.130,.047,.026),.006)
        plate(s,lamps,lbl+"rear indicator",lens_tile.finish(Vec3(.84,.26,.018),.16,.12),Vec3(side*.802,.870,-2.775),
              Vec3(.132,.086,.027),.007)
    plate(s,body,"Fuel filler flap",paint,Vec3(.895,1.038,-1.337),Vec3(.014,.136,.165),.006)


def add_interior(mut s: Stage3D, cab: Int, rubber: StageMaterial, chrome: StageMaterial, grain: Tile):
    var weave=cloth(s)
    var fabric=weave.finish(Vec3(.22,.25,.265),.93,repeats=7)
    var inlay=weave.finish(Vec3(.36,.39,.39),.92,repeats=4)
    var plastic=grain.finish(Vec3(.066,.081,.088),.57,repeats=7)
    var dashgrey=grain.finish(Vec3(.179,.191,.189),.67,repeats=6)
    plate(s,cab,"Cab carpet",weave.finish(Vec3(.094,.10,.105),.97,repeats=14),Vec3(0,.647,-.022),Vec3(1.592,.045,1.980),.015)
    for i in range(2):
        var side=Float32(2*i-1)
        var lbl=String("Right ") if i==0 else String("Left ")
        var x=side*.424
        plate(s,cab,lbl+"front seat base",fabric,Vec3(x,.785,.143),Vec3(.502,.176,.515),.075)
        plate(s,cab,lbl+"front seat cushion insert",inlay,Vec3(x,.866,.151),Vec3(.362,.043,.408),.016)
        plate(s,cab,lbl+"front seat backrest",fabric,Vec3(x,1.093,-.101),Vec3(.479,.572,.137),.060,Vec3(-11,0,0))
        plate(s,cab,lbl+"front head restraint",fabric,Vec3(x,1.475,-.176),Vec3(.244,.176,.137),.049)
        bar(s,cab,lbl+"front head restraint posts",chrome,Vec3(x,1.329,-.146),Vec3(x,1.430,-.169),.015)
        plate(s,cab,lbl+"rear head restraint",fabric,Vec3(x,1.411,-.904),Vec3(.248,.155,.125),.046)
        for j in range(2):
            var front = j==0
            var where=String("front") if front else String("rear")
            var zone=String("F") if front else String("R")
            var suffix=String("R") if i==0 else String("L")
            var door=s.group("Door "+zone+suffix+" assembly",parent=cab)
            var z: Float32 = .460 if front else -.470
            plate(s,door,lbl+where+" door card",dashgrey,Vec3(side*.777,.942,z),Vec3(.043,.450,.857),.018)
            plate(s,door,lbl+where+" door armrest",plastic,Vec3(side*.739,.969,z),Vec3(.073,.055,.366),.020)
            plate(s,door,lbl+where+" inner door release",chrome,Vec3(side*.747,1.061,z+.126),Vec3(.018,.026,.081),.006)
    plate(s,cab,"Rear bench cushion",fabric,Vec3(0,.786,-.667),Vec3(1.472,.168,.442),.063)
    plate(s,cab,"Rear bench backrest",fabric,Vec3(0,1.065,-.908),Vec3(1.467,.477,.121),.057,Vec3(-8,0,0))
    plate(s,cab,"Dashboard upper pad",plastic,Vec3(0,1.213,.763),Vec3(1.579,.104,.365),.045)
    plate(s,cab,"Dashboard fascia",dashgrey,Vec3(0,1.110,.745),Vec3(1.501,.215,.231),.054)
    plate(s,cab,"Glovebox lid",dashgrey,Vec3(.411,1.062,.620),Vec3(.508,.136,.024),.010)
    plate(s,cab,"Centre stack surround",chrome,Vec3(0,1.127,.592),Vec3(.290,.218,.034),.014)
    plate(s,cab,"Radio head unit",plastic,Vec3(0,1.169,.568),Vec3(.250,.093,.022))
    for i in range(3):
        piece(s,cab,"Heater control dial "+String(i+1),cylinder(.022,.022,.022,18),plastic,
            Vec3(Float32(i-1)*.079,1.065,.557),Vec3(90,0,0))
    plate(s,cab,"Instrument binnacle",plastic,Vec3(-.425,1.250,.707),Vec3(.371,.128,.207),.052)
    for i in range(2):
        piece(s,cab,"Instrument dial "+String(i+1),cylinder(.046,.046,.013,24),
              mat_pbr(Vec3(.31,.32,.30),roughness=.36),Vec3(-.499+.148*Float32(i),1.258,.603),Vec3(90,0,0))
    bar(s,cab,"Steering column",plastic,Vec3(-.425,1.091,.701),Vec3(-.425,1.157,.474),.042)
    piece(s,cab,"Steering wheel rim",torus(.147,.016,36,8),plastic,Vec3(-.425,1.166,.456),Vec3(68,0,0))
    plate(s,cab,"Driver airbag cover",plastic,Vec3(-.425,1.164,.459),Vec3(.143,.093,.065),.023,Vec3(-15,0,0))
    for i in range(3):
        var angle = Float32(i)*2*PI/3+.50
        var cx=cos(angle)*.137
        var cy=sin(angle)*.137
        bar(s,cab,"Steering spoke "+String(i+1),plastic,Vec3(-.425,1.166,.456),
            Vec3(-.425+cx,1.166+cy*.92,.456+cy*.39),.016)
    plate(s,cab,"Transmission tunnel console",plastic,Vec3(0,.751,.137),Vec3(.230,.153,.586),.032)
    bar(s,cab,"Gear lever",rubber,Vec3(.029,.819,.264),Vec3(.045,1.024,.217),.020)
    piece(s,cab,"Gear knob",sphere(.042,16),plastic,Vec3(.045,1.025,.217))
    bar(s,cab,"Transfer selector lever",rubber,Vec3(-.062,.810,.198),Vec3(-.080,.962,.130),.017)
    piece(s,cab,"Transfer selector knob",sphere(.033,16),plastic,Vec3(-.080,.964,.130))
    bar(s,cab,"Parking brake lever",rubber,Vec3(-.074,.810,-.071),Vec3(-.077,.882,.085),.019)
    var pedals: List[String]=["Accelerator pedal","Brake pedal","Clutch pedal"]
    for i in range(3):
        plate(s,cab,pedals[i],rubber,Vec3(-.571+.105*Float32(i),.775,.779),Vec3(.056,.087,.031),.009,Vec3(-24,0,0))
    plate(s,cab,"Interior rearview mirror",plastic,Vec3(0,1.593,.586),Vec3(.225,.074,.044),.018)
    plate(s,cab,"Roof headliner",dashgrey,Vec3(0,1.737,-.274),Vec3(1.309,.023,1.384),.009)


def add_body(mut stage: Stage3D):
    var body=stage.group("Bodywork")
    var cab=stage.group("Cabin")
    var bed=stage.group("Cargo bed")
    var lighting=stage.group("Lighting")
    var glass=stage.group("Glazing")
    var paint=enamel(stage)
    var grain=moulded_grain(stage)
    var lens_tile=optics(stage)
    var plate_map=display_plate(stage)
    var rubber=mat_pbr(Vec3(.030,.039,.045),roughness=.67)
    var chrome=mat_pbr(Vec3(.71,.76,.78),roughness=.23,metallic=.84)
    add_front(stage,body,lighting,paint,rubber,chrome,lens_tile,plate_map)
    add_cab(stage,body,glass,lighting,paint,rubber,chrome)
    add_bed(stage,bed,lighting,body,paint,rubber,chrome,grain,lens_tile,plate_map)
    add_interior(stage,cab,rubber,chrome,grain)
