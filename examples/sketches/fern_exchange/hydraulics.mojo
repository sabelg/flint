"""Filtration beds and stepped river outlet on the north service route."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from craft import BRASS, IRON, PI, block, quad, rod
from hydro_workers import sampling_robot, valve_robot
from botany import crown, ground_cover
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED

comptime HYDRO_ART="examples/sketches/fern_exchange/"
comptime STEEL=UInt32(0xff687979)
comptime GRAPHITE=UInt32(0xff3d484a)
comptime COPPER=UInt32(0xffac7148)
comptime VERDIGRIS=UInt32(0xff657f70)
comptime CONCRETE=UInt32(0xffb9b6a8)
comptime PALE=UInt32(0xffdfdfcf)
comptime WARNING=UInt32(0xffb7a16c)

def panel(mut m: MeshBuilder,x0: Float32,x1: Float32,y: Float32,z0: Float32,z1: Float32,color: UInt32):
    quad(m,Vec3(x0,y,z1),Vec3(x1,y,z1),Vec3(x1,y,z0),Vec3(x0,y,z0),color)

def pipe(mut m: MeshBuilder,a: Vec3,b: Vec3,r: Float32,color: UInt32):
    m.add_cylinder(a,b,r,r,segments=16,color=color)

def coupling(mut m: MeshBuilder,p: Vec3,axis: Vec3,r: Float32):
    pipe(m,p-axis*.042,p+axis*.042,r*1.20,GRAPHITE)
    pipe(m,p-axis*.024,p+axis*.024,r*1.23,BRASS)

def elbow(mut m: MeshBuilder,a: Vec3,corner: Vec3,b: Vec3,r: Float32):
    var prev=a
    for i in range(1,9):
        var t=Float32(i)/8
        var p=a*((1-t)*(1-t))+corner*(2*t*(1-t))+b*(t*t)
        pipe(m,prev,p,r,COPPER)
        prev=p

def screen(mut m: MeshBuilder,x: Float32,z: Float32,width: Float32,length: Float32):
    block(m,x,.006,z,width,.028,length,GRAPHITE)
    for i in range(Int(length/.14)):
        block(m,x,.025,z-length*.5+.07+.14*Float32(i),width-.035,.024,.038,STEEL)
    for j in range(2):
        block(m,x+Float32(2*j-1)*(width*.5-.027),.029,z,.047,.035,length,BRASS)

def reservoir(mut metal: MeshBuilder,mut water: MeshBuilder,mut lights: MeshBuilder,x: Float32,z: Float32):
    var floor=Vec3(x,.025,z)
    pipe(metal,floor,floor+Vec3(0,.16,0),1.37,GRAPHITE)
    # Pressed stainless staves, open head, one inspection light and a brass ladder.
    for i in range(28):
        var a=Float32(i)*2*PI/28
        var b=Float32(i+1)*2*PI/28
        var pa=Vec3(1.22*cos(a),0,1.22*sin(a))+floor
        var pb=Vec3(1.22*cos(b),0,1.22*sin(b))+floor
        var up=Vec3(0,2.40,0)
        quad(metal,pb,pa,pa+up,pb+up,UInt32(0xff809294)+UInt32((i*5)%6)*0x00030302)
        for level in range(3):
            var lift=Vec3(0,.21+Float32(level)*1.10,0)
            rod(metal,pa+lift,pb+lift,.043,PALE if level==2 else GRAPHITE)
        if i%4==0: rod(metal,pa,pa+up,.040,GRAPHITE)
        var c=Vec3(x,1.95,z)
        var w0=Vec3(pa.x,1.95,pa.z)
        var w1=Vec3(pb.x,1.95,pb.z)
        var ix=water.add_vertex(c,Vec3(0,1,0),.5,.5,0xffb2e0d9)
        _=water.add_vertex(w0,Vec3(0,1,0),.5+.49*cos(a),.5+.49*sin(a),0xff8dc1c0)
        _=water.add_vertex(w1,Vec3(0,1,0),.5+.49*cos(b),.5+.49*sin(b),0xff8dc1c0)
        water.add_tri(ix,ix+2,ix+1)
    for j in range(2):
        var a=Vec3(x-.24+Float32(j)*.48,.16,z+1.26)
        rod(metal,a,a+Vec3(0,2.45,0),.038,BRASS)
    for j in range(8):
        var a=Vec3(x-.24,.30+Float32(j)*.29,z+1.26)
        rod(metal,a,a+Vec3(.48,0,0),.025,STEEL)
    for j in range(2):
        var a=Vec3(x+Float32(2*j-1)*.82,.48,z+.92)
        var axis=Vec3(Float32(2*j-1)*.64,0,.76)
        pipe(metal,a,a+axis*.09,.135,GRAPHITE)
        pipe(lights,a+axis*.092,a+axis*.112,.089,0xffffffff)

def lily_bed(mut metal: MeshBuilder,mut water: MeshBuilder,mut flora: MeshBuilder,x: Float32,z: Float32,seed: Int):
    block(metal,x,.18,z,2.65,.36,3.30,GRAPHITE)
    block(metal,x,.382,z,2.76,.10,3.41,BRASS)
    panel(water,x-1.27,x+1.27,.441,z-1.58,z+1.58,0xffa6dfcc)
    for i in range(17):
        var px=x+Float32((i*37+seed*7)%89)/42-.99
        var pz=z+Float32((i*41+seed*19)%83)/32-1.31
        var c=Vec3(px,.46+Float32(i%3)*.007,pz)
        var r=.125+Float32((seed+i*7)%8)*.018
        var n=Vec3(0,1,0)
        for k in range(10):
            var a=.5+Float32(k)*.56+Float32(i)
            var b=a+.56
            var ca=c+Vec3(r*cos(a),.015,r*sin(a))
            var cb=c+Vec3(r*cos(b),.015,r*sin(b))
            var shade=UInt32(0xff577c4b)+UInt32((i*7+k)%6)*0x00070502
            var t=flora.add_vertex(c,n,.5,.5,0xff777d44)
            _=flora.add_vertex(ca,n,0,1,shade)
            _=flora.add_vertex(cb,n,1,1,shade)
            flora.add_tri(t,t+2,t+1)
        if i%4==1:
            for k in range(5):
                var a=Float32(k)*1.2566
                var p=c+Vec3(.035*cos(a),.056,.035*sin(a))
                flora.add_ellipsoid(p,Vec3(.048,.051,.048),rings=3,segments=6,color=0xffd0b0bd)

def enamel_plate(mut m: MeshBuilder, center: Vec3, sideways: Vec3, row: Int):
    var up=Vec3(0,.245*sideways.length(),0)
    var n=sideways.cross(up).normalized()
    var v=Float32(row)*.25
    var j=m.add_vertex(center-sideways-up,n,.002,v+.249)
    _=m.add_vertex(center+sideways-up,n,.998,v+.249)
    _=m.add_vertex(center+sideways+up,n,.998,v+.001)
    _=m.add_vertex(center-sideways+up,n,.002,v+.001)
    m.add_quad(j,j+1,j+2,j+3)

def add_nameplates(mut stage: Stage3D,var plates: MeshBuilder,p: Vec3):
    var enamel=mat_pbr(Vec3(.98,.96,.90),roughness=.36,metallic=.22,albedo_tex=stage.load_texture(HYDRO_ART+"hydro-plates.jpg"))
    enamel.asset.emissive=Vec3(.13,.13,.12)
    _=stage.add(plates^.finish(),enamel,pos=p,cast_shadows=False,name="Waterworks enamel casting plates")

def gate_frame(mut metal: MeshBuilder,mut trim: MeshBuilder,mut lamps: MeshBuilder,z: Float32,width: Float32):
    # A ribbed barrel arch with its full opening above the walkable envelope.
    for band in range(2):
        var zz=z+Float32(band)*.64
        for side in range(2):
            var sign=Float32(2*side-1)
            var foot=Vec3(sign*width,0,zz)
            block(metal,foot.x,1.14,zz,.30,2.28,.32,GRAPHITE)
            block(trim,foot.x,.19,zz,.48,.38,.56,STEEL)
            block(trim,foot.x,2.27,zz,.45,.24,.46,STEEL)
            if band==1:
                block(lamps,foot.x-sign*.164,1.46,zz,.04,.57,.12,0xfff5d79c)
        for i in range(16):
            var a=Float32(i)*PI/16
            var b=Float32(i+1)*PI/16
            var p=Vec3(width*cos(a),2.27+2.53*sin(a),zz)
            var q=Vec3(width*cos(b),2.27+2.53*sin(b),zz)
            rod(metal,p,q,.16,GRAPHITE)
            rod(trim,p+Vec3(.10*cos(a),.10*sin(a),0),q+Vec3(.10*cos(b),.10*sin(b),0),.064,STEEL)
            if band==0 and i%2==0:
                rod(trim,p,p+Vec3(0,0,.64),.087,BRASS)
                rod(metal,p,q+Vec3(0,0,.64),.049,GRAPHITE)

def insulate(mut m: MeshBuilder, x: Float32,z: Float32):
    # Upright suction pumps: motor bonnet, cast volute and a row of cooling fins.
    var axle=Vec3(0,0,1)
    var c=Vec3(x,.69,z)
    block(m,x,.13,z,1.06,.24,1.61,GRAPHITE)
    pipe(m,c-axle*.59,c+axle*.32,.39,VERDIGRIS)
    for i in range(8):
        pipe(m,c+axle*(Float32(i)*.09-.45),c+axle*(Float32(i)*.09-.418),.43,STEEL)
    pipe(m,c+axle*.33,c+axle*.52,.48,GRAPHITE)
    pipe(m,c+axle*.53,c+axle*.62,.28,BRASS)
    for i in range(8):
        var a=Float32(i)*PI*.25
        var nut=c+Vec3(.39*cos(a),.39*sin(a),.52)
        pipe(m,nut,nut+axle*.055,.045,STEEL)

def pump_house(mut stage: Stage3D,mut steel: MeshBuilder,mut copper: MeshBuilder,cz: Float32):
    var glazing=MeshBuilder(double_sided=True)
    var leaves=MeshBuilder(double_sided=True)
    for side in range(2):
        var s=Float32(2*side-1)
        var x=s*9.07
        # Tall rear bays and a low front parapet leave the visitor's view open.
        for j in range(6):
            var z=-9.90+Float32(j)*1.77
            var a=Vec3(x,2.12,z)
            var b=a+Vec3(0,0,1.76)
            quad(glazing,a,b,b+Vec3(0,2.47,0),a+Vec3(0,2.47,0),0xff9aaea4)
            rod(steel,a,a+Vec3(0,2.53,0),.063,GRAPHITE)
            for k in range(3):
                var up=Vec3(0,Float32(k)*1.23,0)
                rod(steel,a+up,b+up,.049,STEEL)
        var root=Vec3(s*5.44,4.51,-9.63)
        for j in range(5):
            var t=Float32(j)/5
            var a=root+Vec3(3.35*s*t,0,0)
            var b=a+Vec3(.663*s,0,0)
            quad(glazing,a,b,b+Vec3(0,1.62,0),a+Vec3(0,1.62,0),0xffb2b9a3)
            rod(steel,a,a+Vec3(0,1.65,0),.043,GRAPHITE)
        block(steel,s*7.11,6.19,-9.60,3.60,.19,.50,GRAPHITE)
        var a=Vec3(s*4.18,0,-9.55)
        pipe(copper,a,a+Vec3(0,2.50,0),.153,COPPER)
        rod(steel,a+Vec3(0,2.56,0),a+Vec3(0,2.79,0),.18,GRAPHITE)
        for j in range(20):
            var z=-8.9+Float32(j)*.90
            crown(leaves,Vec3(s*(8.28+.14*sin(Float32(j))),2.12,z),.48+.11*Float32(j%4),23*side+j,j%6==0)
        for j in range(7):
            var z=-7.5+Float32(j)*1.26
            block(steel,s*7.14,.30,z,1.6,.58,1.25,GRAPHITE)
            crown(leaves,Vec3(s*7.18,.60,z),.78+.15*Float32(j%3),233+j*9+side,j%3==0)
            ground_cover(leaves,Vec3(s*6.70,.59,z+.36),.55,j+45)
        for j in range(9):
            var z=-8.6+Float32(j)*1.97
            ground_cover(leaves,Vec3(s*8.08,2.11,z),.45,j+21*side)
        # Sump standpipe and bolted pump gauge beside each clarifier.
        var v=Vec3(s*3.70,.03,-5.86+Float32(side)*2.4)
        pipe(steel,v,v+Vec3(0,.89,0),.125,VERDIGRIS)
        var axis=Vec3(-s*.73,.15,.57).normalized()
        pipe(copper,v+Vec3(0,1.02,0)-axis*.08,v+Vec3(0,1.02,0)+axis*.08,.19,BRASS)
        pipe(steel,v+Vec3(0,1.02,0)+axis*.085,v+Vec3(0,1.02,0)+axis*.089,.15,PALE)
        var center=v+Vec3(0,1.02,0)+axis*.092
        rod(steel,center,center+Vec3(.058,.092,.061*s),.012,GRAPHITE)
    var mat=mat_pbr(Vec3(.97,1,.90),roughness=.68,albedo_tex=stage.load_texture(HYDRO_ART+"herbarium.png"))
    mat.asset.alpha_cutoff=.33
    mat.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(leaves^.finish(),mat,pos=Vec3(0,0,cz),cast_shadows=False,name="Filtration terrace planting")
    var win=mat_pbr(Vec3(.76,.86,.79),roughness=.32,albedo_tex=stage.load_texture(HYDRO_ART+"rolled-glass.jpg"))
    win.asset.emissive=Vec3(.20,.24,.22)
    _=stage.add(glazing^.finish(),win,pos=Vec3(0,0,cz),cast_shadows=False,name="Condensate clerestories")

def condensate_works(mut stage: Stage3D,cz: Float32) raises:
    var p=Vec3(0,0,cz)
    var deck=MeshBuilder()
    var stone=MeshBuilder()
    var steel=MeshBuilder(double_sided=True)
    var copper=MeshBuilder()
    var leaves=MeshBuilder(double_sided=True)
    var water=MeshBuilder(double_sided=True)
    var lamps=MeshBuilder()
    var plates=MeshBuilder(double_sided=True)
    panel(deck,-9.5,9.5,0,-10,10,0xffffffff)
    for side in range(2):
        var sign=Float32(2*side-1)
        insulate(steel,sign*5.28,-6.80)
    sampling_robot(stage,cz)
    for side in range(2):
        var s=Float32(2*side-1)
        var tx=s*5.07
        var outer=s*8.78
        for n in range(8):
            var z=Float32(n)*2.5-8.75
            block(stone,outer,1.02,z,.48,2.04,2.49,CONCRETE)
            block(steel,outer,2.06,z,.57,.13,2.53,VERDIGRIS)
            block(steel,outer,2.88,z,.12,1.55,.11,GRAPHITE)
            if n%3==0: screen(steel,s*3.69,z,.52,2.31)
        for j in range(2):
            var v=Vec3(outer-s*(.50+Float32(j)*.27),1.16+Float32(j)*.80,-9.65)
            pipe(copper,v,v+Vec3(0,0,19.30),.13+.10*Float32(j),COPPER)
            for k in range(8): coupling(copper,v+Vec3(0,0,.55+Float32(k)*2.58),Vec3(0,0,1),.13+.10*Float32(j))
        var z=Float32(-3+side*3)
        reservoir(steel,water,lamps,tx,z)
        # Both ID boards face the pump-floor approach. Standoffs bridge the tank curve.
        var outward=Vec3(-.64,0,.77)
        var lateral=Vec3(-.77,0,-.64)
        var plate=Vec3(tx,1.43,z)+outward*1.245
        for j in range(2):
            var rail=plate+lateral*(Float32(2*j-1)*.46)
            pipe(steel,rail-outward*.16,rail,.045,GRAPHITE)
        enamel_plate(plates,plate+outward*.012,lateral*.58,side)
        # The inlet discharges just above the waterline with expanding foam rings.
        pipe(water,Vec3(tx,1.97,z),Vec3(tx,2.33,z),.16,0xffbedfd6)
        for ring in range(2):
            var radius=.28+.27*Float32(ring)
            for arc in range(15):
                if (arc+ring)%8==0: continue
                var t=2*PI*Float32(arc)/15
                var u=t+2*PI/15
                rod(water,Vec3(tx+radius*cos(t),1.97,z+radius*sin(t)),Vec3(tx+radius*cos(u),1.97,z+radius*sin(u)),.012,0xffe1eee3)
        var a=Vec3(outer-s*.48,1.48,z)
        var b=Vec3(a.x,3.30,z)
        var c=Vec3(tx,3.30,z)
        pipe(copper,a,b-Vec3(0,.49,0),.24,COPPER)
        elbow(copper,b-Vec3(0,.49,0),b,b-Vec3(s*.53,0,0),.24)
        pipe(copper,b-Vec3(s*.53,0,0),c+Vec3(s*.49,0,0),.24,COPPER)
        elbow(copper,c+Vec3(s*.49,0,0),c,c-Vec3(0,.48,0),.24)
        pipe(copper,c-Vec3(0,.48,0),c-Vec3(0,.99,0),.24,COPPER)
        coupling(copper,c+Vec3(s*.70,0,0),Vec3(1,0,0),.24)
        lily_bed(steel,water,leaves,s*4.92,4.85+Float32(1-side)*.32,side+1)
        # The scum baffle straddles the tank, leaving its round top and inlet visible.
        for k in range(2):
            var q=Vec3(tx+Float32(2*k-1)*.32,2.02,z+1.04)
            rod(steel,q,q+Vec3(0,0,-2.08),.035,GRAPHITE)
        for k in range(7):
            var q=Vec3(tx-.36,2.055,z-.89+.29*Float32(k))
            rod(steel,q,q+Vec3(.72,0,0),.024,STEEL)
        # Spare transfer valves and the glazed pump-house siding beyond them.
        for k in range(2):
            var z0= -7.34+Float32(k)*.71
            var a0=Vec3(s*6.64,.23,z0)
            pipe(copper,a0,a0+Vec3(0,1.75,0),.092,VERDIGRIS)
            rod(steel,a0+Vec3(0,1.56,0),a0+Vec3(-s*.35,1.56,0),.046,STEEL)
            var center=a0+Vec3(-s*.38,1.56,0)
            for j in range(12):
                var t=Float32(j)*PI/6
                var q=center+Vec3(0,.26*sin(t),.26*cos(t))
                rod(copper,q,center+Vec3(0,.26*sin(t+PI/6),.26*cos(t+PI/6)),.028,0xffb36b4c)
                if j%3==0: rod(copper,center,q,.018,0xffb36b4c)
        block(steel,s*7.06,2.26,-9.60,4.30,4.52,.31,GRAPHITE)
        for j in range(9):
            block(steel,s*7.06,.56+Float32(j)*.42,-9.36,4.07,.18,.23,VERDIGRIS)
        for j in range(3):
            block(steel,s*(4.97+Float32(j)*2.01),2.26,-9.23,.082,4.55,.16,STEEL)
        _=stage.point_light(Vec3(tx,2.64,cz+z+1.84),Vec3(.58,.84,.85),10,5.4)
    gate_frame(steel,copper,lamps,-9.13,3.61)
    add_nameplates(stage,plates^,p)
    pump_house(stage,steel,copper,cz)
    var deckmap=stage.load_texture(HYDRO_ART+"hydro-deck.jpg")
    var concrete=stage.load_texture(HYDRO_ART+"hydro-concrete.jpg")
    var wear=stage.load_texture(HYDRO_ART+"hydro-cladding.jpg")
    var grain=stage.load_texture(HYDRO_ART+"iron-normal.jpg","normal")
    _=stage.add(deck^.finish(),mat_pbr(Vec3(1,.98,.92),roughness=.98,metallic=.80,albedo_tex=deckmap,normal_tex=stage.load_texture(HYDRO_ART+"hydro-deck-normal.jpg","normal"),orm_tex=stage.load_texture(HYDRO_ART+"hydro-deck-orm.jpg","orm"),clearcoat=.18),pos=p,name="Condensate pump floor")
    _=stage.add(stone^.finish(),mat_pbr(Vec3(.68,.72,.71),roughness=.81,albedo_tex=concrete),pos=p,name="Condensate retaining walls")
    _=stage.add(steel^.finish(),mat_pbr(Vec3(.94,.99,.98),roughness=.41,metallic=.56,albedo_tex=wear,normal_tex=grain),pos=p,name="Open clarifiers and ladders")
    _=stage.add(copper^.finish(),mat_pbr(Vec3(1,.93,.83),roughness=.36,metallic=.67,albedo_tex=wear,normal_tex=grain),pos=p,name="Copper inlet headers")
    _=stage.add(leaves^.finish(),mat_pbr(Vec3(.96,1,.87),roughness=.58),pos=p,cast_shadows=False,name="Lily filtration beds")
    _=stage.add(water^.finish(),mat_pbr(Vec3(.99,1,1),roughness=.20,metallic=.24,albedo_tex=stage.load_texture(HYDRO_ART+"hydro-pool.jpg"),clearcoat=.72),pos=p,cast_shadows=False,name="Clarified water")
    _=stage.add(lamps^.finish(),mat_emissive(Vec3(1,.89,.64),1.7),pos=p,cast_shadows=False,name="Pump telltales")

def promenade_half(z: Float32)->Float32:
    # A broad viewing bay bows out on either side of the suspended gangway.
    var bulge=cos(z*PI/20)
    return 3.57+.69*bulge*bulge*bulge*bulge

def radial_rail(mut m: MeshBuilder,x: Float32,z: Float32):
    for j in range(18):
        var a=Float32(j)*PI/9
        var b=Float32(j+1)*PI/9
        var u=Vec3(x+1.42*cos(a),.92,z+1.42*sin(a))
        var v=Vec3(x+1.42*cos(b),.92,z+1.42*sin(b))
        rod(m,u,v,.033,BRASS)
        if j%3==0: rod(m,u,u-Vec3(0,.89,0),.041,GRAPHITE)

def outfall(mut masonry: MeshBuilder,mut falls: MeshBuilder,mut metal: MeshBuilder,mut foam: MeshBuilder,z: Float32):
    # Curved lips turn three blue-green reservoirs into aerated falling sheets.
    for tier in range(3):
        var drop=Float32(1.62)
        var y=Float32(2-tier)*drop+.07
        var x=8.88-Float32(tier)*1.54
        var h=y+1.62
        var reach=Float32(1.49)
        block(masonry,x-reach*.45,y-h*.5-.06,z,reach,h,5.19,0xff8b958c)
        var p0=Vec3(x+.03,y+.012,z-2.44)
        var p1=p0+Vec3(-.96,0,0)
        var p2=p1+Vec3(-.34,-.10,0)
        var p3=p2+Vec3(-.18,-.22,0)
        var p4=p3+Vec3(-.09,-drop+.32,0)
        var span=Vec3(0,0,4.88)
        for section in range(4):
            var a=p0 if section==0 else (p1 if section==1 else (p2 if section==2 else p3))
            var b=p1 if section==0 else (p2 if section==1 else (p3 if section==2 else p4))
            # Each sheet has four independent quads. The freestanding animation
            # uses the same arc-length coordinates to scroll the surface smoothly.
            var v0=Float32(0 if section==0 else (.36 if section==1 else (.50 if section==2 else .65)))
            var v1=Float32(.36 if section==0 else (.50 if section==1 else (.65 if section==2 else 1.15)))
            var n=((b-a).cross(span)).normalized()
            var c=UInt32(0xff9bbabd if section==0 else (0xffbdd6d6 if section==1 else 0xffe7f5ed))
            var i=falls.add_vertex(a,n,0,v0,c)
            _=falls.add_vertex(a+span,n,2,v0,c)
            _=falls.add_vertex(b+span,n,2,v1,c)
            _=falls.add_vertex(b,n,0,v1,c)
            falls.add_quad(i,i+1,i+2,i+3)
        for bank in range(2):
            var rz=z+Float32(2*bank-1)*2.57
            block(masonry,x-.62,y-.65,rz,1.65,1.93,.34,0xff8f968f)
            block(metal,x-.62,y+.34,rz,1.72,.08,.38,GRAPHITE)
        for j in range(18):
            var k=Float32(j)
            var cx=p4.x-.037-.075*sin(k*2.40)
            foam.add_ellipsoid(Vec3(cx,p4.y+.034,z-2.27+.265*k),Vec3(.115,.036+.021*cos(k*2.40),.20),rings=3,segments=7,color=UInt32(0xffa8c8c8)+UInt32(j%4)*0x00070707)

def spillway(mut stage: Stage3D,cz: Float32) raises:
    var p=Vec3(0,0,cz)
    var deck=MeshBuilder(double_sided=True)
    var bridge_edges=MeshBuilder(double_sided=True)
    var piers=MeshBuilder()
    var metal=MeshBuilder()
    var water=MeshBuilder(double_sided=True)
    var falls=MeshBuilder(double_sided=True)
    var foam=MeshBuilder()
    var lamps=MeshBuilder()
    var plates=MeshBuilder(double_sided=True)
    for i in range(16):
        var z0=Float32(i)*1.25-10
        var z1=z0+1.25
        var w0=promenade_half(z0)
        var w1=promenade_half(z1)
        for k in range(4):
            var f0=Float32(k)*.5-1
            var f1=f0+.5
            var a=Vec3(w0*f0,0,z0)
            var b=Vec3(w1*f0,0,z1)
            var c=Vec3(w1*f1,0,z1)
            var d=Vec3(w0*f1,0,z0)
            var first=deck.add_vertex(a,Vec3(0,1,0),a.x/9+.5,a.z/20+.5)
            _=deck.add_vertex(b,Vec3(0,1,0),b.x/9+.5,b.z/20+.5)
            _=deck.add_vertex(c,Vec3(0,1,0),c.x/9+.5,c.z/20+.5)
            _=deck.add_vertex(d,Vec3(0,1,0),d.x/9+.5,d.z/20+.5)
            deck.add_quad(first,first+1,first+2,first+3)
        for side in range(2):
            var s=Float32(2*side-1)
            var a=Vec3(s*w0,.018,z0)
            var b=Vec3(s*w1,.018,z1)
            quad(bridge_edges,b,a,a-Vec3(0,.39,0),b-Vec3(0,.39,0),0xff8d9490)
            # Cantilevered cast-iron knee brackets support the granite bullnose.
            if i%2==0:
                rod(metal,a-Vec3(0,.30,0),a+Vec3(-s*.92,-1.36,0),.093,GRAPHITE)
            rod(metal,a,b,.039,GRAPHITE)
            rod(metal,a,a+Vec3(0,.84,0),.030,GRAPHITE)
            for j in range(2):
                var up=Vec3(0,.42+.41*Float32(j),0)
                rod(metal,a+up,b+up,.019+.010*Float32(j),BRASS)
        if i%4==1:
            var x=Float32(2*((i//4)%2)-1)*2.44
            screen(metal,x,z0+.625,.52,.67)
    for side in range(2):
        var s=Float32(2*side-1)
        for j in range(8):
            var z=Float32(j)*2.5-10
            if side==0:
                panel(water,-9.55,-3.3,-1.64,z,z+2.5,0xffc3dfe3)
            else:
                panel(water,3.3,9.55,-1.64,z,z+2.5,0xffc3dfe3)
        for j in range(3):
            var z=-9.0+Float32(j)*8.9
            var a=Vec3(s*3.28,-.4,z)
            rod(metal,a,a+Vec3(-s*.70,-1.2,0),.14,GRAPHITE)
        for k in range(4):
            var z=-8.8+Float32(k)*5.7
            var a=Vec3(s*9.12,-1.65,z)
            var h=Float32(5.30 if side==1 else 3.08)
            block(piers,a.x,a.y+h*.5,z,.62,h,5.69,0xff7a807b)
            block(metal,a.x,h-1.60,z,.72,.13,5.67,GRAPHITE)
    # Collector conduits and their bolted inspection collars sit below the rail.
    for i in range(3):
        var z=Float32(i)*5.75-6.80
        var c=Vec3(-7.29,-1.53,z)
        piers.add_cylinder(c,c+Vec3(0,2.62,0),1.24,1.10,segments=26,color=0xff8a968d)
        pipe(metal,c+Vec3(0,2.62,0),c+Vec3(0,2.79,0),1.14,GRAPHITE)
        pipe(metal,c+Vec3(0,2.80,0),c+Vec3(0,2.84,0),.93,STEEL)
        radial_rail(metal,c.x,z)
        for j in range(4):
            var a=Float32(j)*PI*.5+.46
            var top=c+Vec3(1.10*cos(a),2.73,1.10*sin(a))
            rod(metal,top,top-Vec3(0,2.58,0),.053,GRAPHITE)
        var u=Vec3(-8.53,.64,z)
        pipe(metal,u,u+Vec3(2.24,0,0),.35,STEEL)
        for j in range(4): coupling(metal,u+Vec3(.44*Float32(j),0,0),Vec3(1,0,0),.35)
        var l=Vec3(-6.24,.43,z+.20)
        pipe(lamps,l,l+Vec3(.09,0,0),.078,0xffffffff)
    for run in range(2):
        var z= -4.36+Float32(run)*8.22
        outfall(piers,falls,metal,foam,z)
    # The inclined pressure main sweeps out of the rear powerhouse. Its
    # riveted collars and supporting crossheads span only the lower race.
    var heel=Vec3(-7.20,-1.57,-4.65)
    var crown_point=Vec3(-8.13,5.50,-7.86)
    var axis=(crown_point-heel).normalized()
    pipe(metal,heel,crown_point,.75,GRAPHITE)
    for i in range(6):
        var center=heel+(crown_point-heel)*((Float32(i)+.22)/6)
        pipe(metal,center-axis*.073,center+axis*.073,.795,STEEL)
    for side in range(2):
        var sx=Float32(2*side-1)
        var base=Vec3(sx*6.72,-1.59,-9.56)
        block(piers,base.x,1.85,base.z,5.11,6.88,.79,0xff98a4a0)
        block(metal,base.x,5.40,base.z,5.24,.18,1.04,GRAPHITE)
        for k in range(4):
            var x=base.x-1.77+Float32(k)*1.18
            block(metal,x,3.98,-9.105,.88,1.56,.14,VERDIGRIS)
            for j in range(3):
                block(metal,x,3.45+.49*Float32(j),-9.018,.91,.055,.068,STEEL)
            block(metal,x,3.98,-9.015,.055,1.55,.064,GRAPHITE)
        # Two service landings connect the inspection tunnels to the dry gallery.
        var inside=3.52*sx
        var center_x=(inside+base.x)*.5
        block(piers,center_x,-.26,-7.95,3.22,.47,1.75,0xffb7b6a9)
        for edge in range(2):
            var side_z=Float32(-8.76) if edge==0 else Float32(-7.14)
            var a=Vec3(inside,.76,side_z)
            var b=Vec3(base.x,.76,side_z)
            rod(metal,a,b,.034,BRASS)
            rod(metal,a-Vec3(0,.31,0),b-Vec3(0,.31,0),.027,STEEL)
            for j in range(3):
                var pier=a+(b-a)*(Float32(j)*.5)
                rod(metal,pier,pier-Vec3(0,.79,0),.041,GRAPHITE)
        var sign=Vec3(base.x,2.86,-9.10)
        block(metal,sign.x,sign.y,sign.z,2.29,.62,.13,GRAPHITE)
        enamel_plate(plates,sign+Vec3(0,0,.071),Vec3(-1.12,0,0),2+side)
        # The inspection tunnel is a barrel arch recessed into a solid end wall.
        var z=Float32(-9.12)
        var radius=Float32(1.10)
        block(metal,base.x,.36,z+.03,2.19,1.82,.18,0xff252f30)
        for j in range(22):
            var a=PI*Float32(j)/22
            var b=PI*Float32(j+1)/22
            var po=Vec3(base.x+radius*cos(a),1.26+radius*sin(a),z+.14)
            var qo=Vec3(base.x+radius*cos(b),1.26+radius*sin(b),z+.14)
            var tail=po-Vec3(0,.67,0)
            quad(metal,tail,qo-Vec3(0,.67,0),qo,po,0xff354243)
            rod(metal,po,qo,.12,STEEL)
        for j in range(2):
            var x=base.x+Float32(2*j-1)*radius
            rod(metal,Vec3(x,-.71,z+.14),Vec3(x,1.27,z+.14),.115,STEEL)
            block(lamps,x,1.31,z+.284,.07,.31,.044,0xffffffff)
    add_nameplates(stage,plates^,p)
    gate_frame(metal,piers,lamps,-9.03,3.66)
    valve_robot(stage,cz)
    # Every exposed penstock flange has six service bolts around the gasket.
    var perpendicular=axis.cross(Vec3(1,0,0)).normalized()
    var other=axis.cross(perpendicular)
    for i in range(6):
        var center=heel+(crown_point-heel)*((Float32(i)+.22)/6)
        for j in range(6):
            var angle=Float32(j)*PI/3
            var nut=center+(perpendicular*cos(angle)+other*sin(angle))*.758
            pipe(metal,nut-axis*.108,nut+axis*.101,.046,BRASS)
    # Header gates at the far side of the water make visible its upstream source.
    for i in range(3):
        var z=Float32(i)*5.95-6.8
        block(piers,9.15,.82,z,.80,4.95,.62,0xff8c9189)
        block(metal,9.15,3.31,z,.91,.15,.75,GRAPHITE)
    var concrete=stage.load_texture(HYDRO_ART+"hydro-concrete.jpg")
    _=stage.add(deck^.finish(),mat_pbr(Vec3(1,.99,.96),roughness=.99,metallic=.62,albedo_tex=stage.load_texture(HYDRO_ART+"hydro-bridge.jpg"),normal_tex=stage.load_texture(HYDRO_ART+"hydro-bridge-normal.jpg","normal"),orm_tex=stage.load_texture(HYDRO_ART+"hydro-bridge-orm.jpg","orm")),pos=p,name="Spillway service bridge")
    _=stage.add(bridge_edges^.finish(),mat_pbr(Vec3(.90,.93,.90),roughness=.75,albedo_tex=concrete),pos=p,name="Bridge facing stones")
    _=stage.add(piers^.finish(),mat_pbr(Vec3(.92,.97,.95),roughness=.81,albedo_tex=concrete),pos=p,name="Weir steps and abutments")
    _=stage.add(metal^.finish(),mat_pbr(Vec3(.93,.95,.92),roughness=.44,metallic=.59,albedo_tex=stage.load_texture(HYDRO_ART+"iron-wear.jpg")),pos=p,name="Railings and collector conduits")
    _=stage.add(water^.finish(),mat_pbr(Vec3(.91,.96,1),roughness=.16,metallic=.32,clearcoat=.65,albedo_tex=stage.load_texture(HYDRO_ART+"hydro-pool.jpg")),pos=p,cast_shadows=False,name="Spillway lower pool")
    var sheet=mat_pbr(Vec3(.89,.97,1),roughness=.22,metallic=.18,clearcoat=.70,albedo_tex=stage.load_texture(HYDRO_ART+"hydro-cascade.jpg"),normal_tex=stage.load_texture(HYDRO_ART+"hydro-water-normal.jpg","normal"))
    sheet.asset.emissive=Vec3(.26,.28,.27)
    _=stage.add(falls^.finish(),sheet,pos=p,cast_shadows=False,name="Spillway cascades")
    _=stage.add(foam^.finish(),mat_pbr(Vec3(.9,.97,.99),roughness=.51),pos=p,cast_shadows=False,name="Whitewater foam")
    _=stage.add(lamps^.finish(),mat_emissive(Vec3(.96,.91,.69),1.8),pos=p,cast_shadows=False,name="Outlet service lights")
