"""Threshold bridges, wayfinding plates and the last platform railing."""
from std.math import sin, cos
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr, mat_emissive
from flint.sketch import Stage3D
from craft import PI, BRASS, IRON, OXIDE, block, quad, rod
from city_route import ROOM_COUNT, room_center

def sign(mut m: MeshBuilder, x: Float32,y: Float32,z: Float32,room: Int, facing: Float32):
    var n=Vec3(0,0,facing)
    var h=Vec3(1.0*facing,0,0)
    var p=Vec3(x,y,z)
    var up=Vec3(0,.19,0)
    var v=Float32(room)/Float32(ROOM_COUNT)
    var vb=Float32(room+1)/Float32(ROOM_COUNT)
    var k=m.add_vertex(p-h-up,n,.999,vb-.001)
    _=m.add_vertex(p+h-up,n,.001,vb-.001)
    _=m.add_vertex(p+h+up,n,.001,v+.001)
    _=m.add_vertex(p-h+up,n,.999,v+.001)
    m.add_quad(k,k+1,k+2,k+3)

def threshold(mut stage:Stage3D,room:Int) raises:
    var deck=MeshBuilder(double_sided=True)
    var trim=MeshBuilder()
    var enamel=MeshBuilder(double_sided=True)
    var lights=MeshBuilder()
    var end=room_center(room)+10
    var start=Float32(-17.55) if room==1 else end+4
    var y=Float32(.406) if room==1 else Float32(0)
    quad(deck,Vec3(-3.25,y,start),Vec3(3.25,y,start),Vec3(3.25,0,end),Vec3(-3.25,0,end),0xffffffff)
    for side in range(2):
        var s=Float32(2*side-1)
        var px=s*3.03
        var a=Vec3(px,y,start)
        var b=Vec3(px,0,end)
        for i in range(3):
            var t=Float32(i)*.5
            var foot=a+(b-a)*t
            block(trim,foot.x,foot.y+.46,foot.z,.11,.92,.11,IRON)
            block(trim,foot.x,foot.y+.09,foot.z,.26,.18,.26,OXIDE)
        for i in range(2):
            var lift=Vec3(0,.46+.45*Float32(i),0)
            rod(trim,a+lift,b+lift,.038,BRASS)
        var cz=(start+end)*.5
        var board=s*3.36
        block(trim,board,y*.5+1.1,cz,.12,2.2,.14,IRON)
        block(trim,board,y*.5+1.89,cz,2.08,.44,.11,IRON)
        sign(enamel,board,y*.5+1.89,cz+.061,room,1)
        sign(enamel,board,y*.5+1.89,cz-.061,room-1,-1)
        block(lights,px,y+.045,start-.08,.27,.035,.06,0xffffffff)
        block(lights,px,.045,end+.08,.27,.035,.06,0xffffffff)
    if room>1:
        # A pair of ribbed masonry abutments frames the far district. The copper
        # arch is open above the centre so the follow camera can cross the lintel.
        for side in range(2):
            var s=Float32(2*side-1)
            var stone: UInt32=0xff504f48 if room<5 else 0xff494552
            var px=s*4.44
            block(trim,px,1.65,end,1.19,3.3,1.08,stone)
            block(trim,px,.265,end,1.44,.53,1.33,IRON)
            for j in range(4):
                var h=.86+Float32(j)*.76
                block(trim,px,h,end,1.28,.09,1.19,OXIDE)
            for j in range(10):
                var a=Float32(j)*.101
                var b=a+.101
                var v=Vec3(s*4.42*cos(a),3.22+2.07*sin(a),end)
                var w=Vec3(s*4.42*cos(b),3.22+2.07*sin(b),end)
                for k in range(2):
                    var off=Vec3(0,0,Float32(2*k-1)*.26)
                    rod(trim,v+off,w+off,.082,BRASS)
                rod(trim,v-Vec3(0,0,.26),w+Vec3(0,0,.26),.042,IRON)
            var lamp=Vec3(s*3.84,2.23,end+.58)
            block(trim,lamp.x,lamp.y,lamp.z,.15,.68,.18,IRON)
            block(lights,lamp.x,lamp.y,lamp.z+.102,.115,.46,.045,0xfff4c78a)
            # Deck expansion joints, underside bearer and a protected pipe run.
            block(trim,s*3.20,-.23,(start+end)*.5,.18,.46,start-end,IRON)
            rod(trim,Vec3(s*3.34,-.44,start),Vec3(s*3.34,-.44,end),.12,OXIDE)
            for j in range(7):
                var tz=end+(start-end)*Float32(j)/6
                block(trim,s*2.59,.013,tz,.74,.02,.039,IRON)
    _=stage.add(deck^.finish(),mat_pbr(Vec3(.78,.77,.73),roughness=.78,albedo_tex=stage.load_texture("examples/sketches/fern_exchange/court-cobbles.jpg")),name="Passage paving")
    _=stage.add(trim^.finish(),mat_pbr(Vec3(.86,.83,.74),roughness=.51,metallic=.48),name="Passage balustrade")
    var label=mat_pbr(Vec3(.95,.95,.90),roughness=.53,albedo_tex=stage.load_texture("examples/sketches/fern_exchange/passage-signs.png"))
    label.asset.emissive=Vec3(.22,.22,.19)
    _=stage.add(enamel^.finish(),label,cast_shadows=False,name="Enamel destination plates")
    _=stage.add(lights^.finish(),mat_emissive(Vec3(.95,.78,.48),1.48),cast_shadows=False,name="Threshold markers")

def street_frontage(mut stage: Stage3D,room: Int,cz: Float32) raises:
    # The district sits over a service canal. Upper windows remain in view
    # beyond the playable sets as the surveyor crosses the connecting bridges.
    var shell=MeshBuilder(double_sided=True)
    var windows=MeshBuilder(double_sided=True)
    var ribs=MeshBuilder()
    var glow=MeshBuilder(double_sided=True)
    var path=String("examples/sketches/fern_exchange/")
    var stone: UInt32=0xff43544d if room<4 else 0xff45414b
    var sash: UInt32=0xff4b5855 if room<5 else 0xff4a4856
    var lantern: UInt32=0xffffc98a if room<5 else 0xffdac5fb
    quad(shell,Vec3(-21,-8.6,cz+12),Vec3(21,-8.6,cz+12),Vec3(21,-8.6,cz-12),Vec3(-21,-8.6,cz-12),0xff343e40)
    for side in range(2):
        var d=Float32(2*side-1)
        var x=d*13.8
        for bay in range(4):
            var z=cz+9-Float32(bay)*6
            var height=6.35+.46*Float32((room+bay+side)%4)
            block(shell,x,-.75,z,1.45,2*(height+.75),5.98,stone)
            var face=x-d*.76
            block(ribs,face,3.71,z,.40,.25,6,IRON)
            block(ribs,face,height,z,.48,.22,6,OXIDE)
            block(ribs,face,1.92,z+2.83,.34,10.5,.27,sash)
            for tier in range(2):
                var y=Float32(tier)*3.17+.05
                for pane in range(3):
                    var zz=z+Float32(pane-1)*1.68
                    var base=Vec3(face-d*.04,y,zz)
                    var half=Vec3(0,0,.65)
                    var up=Vec3(0,2.18,0)
                    quad(windows,base-half,base+half,base+half+up,base-half+up,0xff8eaba4)
                    block(ribs,face-d*.12,y+.02,zz,.22,.13,1.46,OXIDE)
                    if (pane+bay+tier+side)%4==0:
                        var strip=Vec3(face-d*.10,y+1.82,zz)
                        quad(glow,strip-half,strip+half,strip+half+Vec3(0,.16,0),strip-half+Vec3(0,.16,0),lantern)
            if bay%2==0:
                rod(ribs,Vec3(face-d*.36,-4,z-2.63),Vec3(face-d*.36,height+.30,z-2.63),.14,BRASS)
    if room==ROOM_COUNT-1:
        for j in range(7):
            var x=Float32(j-3)*4
            block(shell,x,-.75,cz-14,3.96,19,2.2,stone)
            block(ribs,x,3.05,cz-12.83,.19,10.4,.34,sash)
            for k in range(4):
                var y=Float32(k)*2.28-1
                block(glow,x+.92,y,cz-12.85,.16,.88,.07,lantern)
    _=stage.add(shell^.finish(),mat_pbr(Vec3(.66,.71,.69),roughness=.85,albedo_tex=stage.load_texture(path+"hydro-concrete.jpg")),name="Canal retaining walls")
    _=stage.add(windows^.finish(),mat_pbr(Vec3(.42,.55,.54),roughness=.33,metallic=.32,albedo_tex=stage.load_texture(path+"rolled-glass.jpg")),name="Upper factory windows")
    _=stage.add(ribs^.finish(),mat_pbr(Vec3(.85,.79,.70),roughness=.49,metallic=.46),name="Foundry cornices")
    _=stage.add(glow^.finish(),mat_emissive(Vec3(.96,.85,.71),.91),cast_shadows=False,name="Clerestory transoms")

def outer_foundries(mut stage: Stage3D) raises:
    # A continuous second street is visible above the set walls and through
    # the archways. Its roofs stay in place while foreground districts stream.
    var masonry=MeshBuilder(double_sided=True)
    var panes=MeshBuilder(double_sided=True)
    var steel=MeshBuilder()
    var lit=MeshBuilder(double_sided=True)
    var base="examples/sketches/fern_exchange/"
    for row in range(2):
        var side=Float32(2*row-1)
        for bay in range(13):
            var z=Float32(-24-12*bay)
            var rate=(bay*7+3*row)%5
            var x=side*(21.8+Float32(rate)*.82)
            var top=9.4+Float32((bay*13+8*row)%7)*1.24
            var edge=Vec3(x,-9,z+6)
            var span=Vec3(0,0,-12)
            var rise=Vec3(0,top+9,0)
            var rear=Vec3(side*5.3,0,0)
            quad(masonry,edge,edge+span,edge+span+rise,edge+rise,0xff555958)
            quad(masonry,edge,edge+rise,edge+rise+rear,edge+rear,0xff444a4b)
            quad(masonry,edge+span,edge+span+rear,edge+span+rear+rise,edge+span+rise,0xff484d4b)
            quad(masonry,edge+rise,edge+span+rise,edge+span+rise+rear,edge+rise+rear,0xff535453)
            for tier in range(3):
                var y=top-1.42-Float32(tier)*2.38
                var a=Vec3(x-side*.10,y,z+5.51)
                var w=Vec3(0,0,-11.02)
                var h=Vec3(0,1.14,0)
                quad(panes,a,a+w,a+w+h,a+h,0xff8c958d)
                for jamb in range(9):
                    var pos=a+w*(Float32(jamb)/8)
                    block(steel,pos.x,pos.y+.55,pos.z,.10,1.22,.09,IRON)
                    if (bay+tier+jamb)%7==0 and jamb<8:
                        var c=pos+Vec3(-side*.055,.83,-.11)
                        var sash=Vec3(0,0,-1.09)
                        quad(lit,c,c+sash,c+sash+Vec3(0,.13,0),c+Vec3(0,.13,0),0xffddac78)
                block(steel,x-side*.16,y-.03,z,.27,.17,11.45,OXIDE)
            if bay%3==0:
                var foot=Vec3(x+side*2.62,top,z-2)
                var cap=foot+Vec3(0,3.6+.49*Float32(rate),0)
                steel.add_cylinder(foot,cap,.51,.33,segments=14,color=0xff474b48)
                rod(steel,cap,cap+Vec3(0,.18,0),.42,IRON)
    var back=Vec3(-31,-9,-178)
    quad(masonry,back,back+Vec3(62,0,0),back+Vec3(62,27,0),back+Vec3(0,27,0),0xff4c4c59)
    for i in range(15):
        var x=Float32(i-7)*3.94
        for tier in range(4):
            var y=Float32(tier)*2.15+6
            var a=Vec3(x-1.43,y,-177.93)
            quad(panes,a,a+Vec3(2.86,0,0),a+Vec3(2.86,1.3,0),a+Vec3(0,1.3,0),0xff827582)
    _=stage.add(masonry^.finish(),mat_pbr(Vec3(.80,.82,.79),roughness=.84,albedo_tex=stage.load_texture(String(base)+"hydro-concrete.jpg")),cast_shadows=False,name="Far foundry masonry")
    _=stage.add(panes^.finish(),mat_pbr(Vec3(.70,.77,.77),roughness=.41,albedo_tex=stage.load_texture(String(base)+"rolled-glass.jpg")),cast_shadows=False,name="Foundry roof glazing")
    _=stage.add(steel^.finish(),mat_pbr(Vec3(.66,.68,.67),roughness=.65,metallic=.29),cast_shadows=False,name="Northlight cornices")
    _=stage.add(lit^.finish(),mat_emissive(Vec3(.92,.74,.52),.96),cast_shadows=False,name="Distant workshop lights")

def platform_end(mut stage: Stage3D):
    var iron=MeshBuilder()
    var z=room_center(ROOM_COUNT-1)-9.78
    for j in range(9):
        var x=Float32(j-4)*.81
        block(iron,x,.54,z,.09,1.08,.11,IRON)
    for j in range(3):
        var up=Float32(j)*.37+.27
        rod(iron,Vec3(-3.46,up,z),Vec3(3.46,up,z),.055,OXIDE)
    _=stage.add(iron^.finish(),mat_pbr(Vec3(.75,.75,.84),roughness=.42,metallic=.57),name="Junction platform railing")

def finish_district(mut stage: Stage3D,first:Int,name:String)->Int:
    # Handles are assigned consecutively as a room is built. Keep any artist's
    # existing local hierarchy inside the identity group used for visibility.
    var group=stage.group(name)
    for handle in range(first,group):
        if stage.parent_of(handle)<0:
            _=stage.reparent(handle,group)
    return group+1
