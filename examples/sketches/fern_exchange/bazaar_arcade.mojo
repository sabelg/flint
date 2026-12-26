"""The Copper Bazaar and Lantern Arcade along the city's northbound promenade."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr, mat_emissive
from market_workers import build_factor, build_projectionist
from botany import leaf, variation
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED
from craft import PI, IRON, OXIDE, BRASS, PLUM, arch, block, quad, rod

comptime ROOT="examples/sketches/fern_exchange/"
comptime PINE=UInt32(0xff8d6754)
comptime STOCK_EDGE=UInt32(0xffa27b5d)
comptime WALNUT=UInt32(0xff694a3b)
comptime COPPER=UInt32(0xffad7350)
comptime SAND=UInt32(0xffd5bf94)
comptime WINE=UInt32(0xff924a46)
comptime INK=UInt32(0xff393a39)
comptime IVORY=UInt32(0xffe7d9b2)

def ball(mut m: MeshBuilder,p: Vec3,r: Vec3,color: UInt32):
    m.add_ellipsoid(p,r,rings=6,segments=12,color=color)

def floor_plane(mut stage: Stage3D,cz: Float32,stem: String,name: String,roughness: Float32) raises:
    var floor=MeshBuilder()
    quad(floor,Vec3(-9.5,0,10),Vec3(9.5,0,10),Vec3(9.5,0,-10),Vec3(-9.5,0,-10),0xffffffff)
    var a=stage.load_texture(String(ROOT)+stem+".jpg")
    var n=stage.load_texture(String(ROOT)+stem+"-normal.jpg","normal")
    var orm=stage.load_texture(String(ROOT)+stem+"-orm.jpg","orm")
    _=stage.add(floor^.finish(),mat_pbr(Vec3(.92,.92,.90),roughness=roughness,clearcoat=.056,albedo_tex=a,normal_tex=n,orm_tex=orm),pos=Vec3(0,0,cz),cast_shadows=False,name=name)

def lantern(mut fittings: MeshBuilder,mut glow: MeshBuilder,x: Float32,y: Float32,z: Float32):
    var base=Vec3(x,y,z)
    fittings.add_cylinder(base,base+Vec3(0,.075,0),.17,.16,segments=10,color=BRASS)
    glow.add_cylinder(base+Vec3(0,.075,0),base+Vec3(0,.42,0),.133,.125,segments=10,color=0xffffffff)
    fittings.add_cylinder(base+Vec3(0,.43,0),base+Vec3(0,.52,0),.16,.09,segments=10,color=COPPER)
    for i in range(5):
        var a=2*PI*Float32(i)/5
        var v=Vec3(.14*cos(a),0,.14*sin(a))
        rod(fittings,base+v,base+v+Vec3(0,.45,0),.013,INK)
    fittings.add_cylinder(base+Vec3(0,.24,0),base+Vec3(0,.264,0),.145,.145,segments=10,color=INK)

def awning_point(x:Float32,y:Float32,z:Float32,side:Float32,w:Float32,depth:Float32,u:Float32,t:Float32)->Vec3:
    # A little excess cloth hangs between three taut stitched cords.
    var sag=.14*sin(PI*t)+.135*sin(PI*u)*sin(PI*t)
    var flutes=.041*cos(u*PI*6)*sin(PI*t)+.031*sin(u*PI*10)*t*t
    return Vec3(x-side*depth*t,y-.54*t-sag+flutes,z+(u-.5)*w)

def awning(mut fabric: MeshBuilder,x: Float32,z: Float32,side: Float32,w: Float32,y: Float32,depth: Float32,striped: Bool,base: UInt32):
    # The scalloped valance hangs from the free edge. Four rows give the fabric a bowed profile.
    for i in range(12):
        var col=IVORY if striped and i%2==1 else base
        var z0=z-w*.5+Float32(i)*w/12
        var z1=z0+w/12
        for k in range(4):
            var a=Float32(k)/4
            var b=Float32(k+1)/4
            var u=Float32(i)/12
            var v=Float32(i+1)/12
            var p=awning_point(x,y,z,side,w,depth,u,a)
            var q=awning_point(x,y,z,side,w,depth,u,b)
            var r=awning_point(x,y,z,side,w,depth,v,b)
            var s=awning_point(x,y,z,side,w,depth,v,a)
            var normal=(q-p).cross(s-p).normalized()
            var first=fabric.add_vertex(p,normal,u,a,col)
            _=fabric.add_vertex(q,normal,u,b,col)
            _=fabric.add_vertex(r,normal,v,b,col)
            _=fabric.add_vertex(s,normal,v,a,col)
            fabric.add_quad(first,first+1,first+2,first+3)
        var tip=awning_point(x,y,z,side,w,depth,Float32(i)/12,1)
        var prev=tip-Vec3(0,.10,0)
        for j in range(4):
            var b=Float32(j+1)/4
            var next=tip+Vec3(0,-.10-.105*sin(PI*b),(z1-z0)*b)
            quad(fabric,prev,next,Vec3(next.x,tip.y,next.z),Vec3(prev.x,tip.y,prev.z),col)
            prev=next

def bazaar_stall(mut wood: MeshBuilder,mut iron: MeshBuilder,mut cloth: MeshBuilder,mut glow: MeshBuilder,side: Float32,z: Float32,style: Int):
    var x=side*6.13
    var front=x-side*.91
    block(wood,x,.46,z,1.67,.88,4.6,WALNUT)
    block(wood,x,.97,z,2.02,.16,4.83,PINE)
    for k in range(5):
        var zz=z+Float32(k)*.87-1.75
        block(wood,front,.49,zz,.15,.65,.80,PINE if k%2 else WINE)
        block(iron,front-side*.087,.60,zz,.055,.045,.25,BRASS)
        # Bins stand forward of the taller back shelf.
        var fx=x-side*.47
        block(wood,fx,1.11,zz,.68,.10,.70,WALNUT)
        for j in range(2):
            block(wood,fx+Float32(2*j-1)*.34,1.21,zz,.048,.22,.72,STOCK_EDGE)
            block(wood,fx,1.21,zz+Float32(2*j-1)*.35,.69,.22,.045,STOCK_EDGE)
        for j in range(6):
            var px=fx+Float32(j%2)*.25-.125
            var pz=zz+Float32(j//2)*.19-.19
            var brassware=(style+k)%3
            if brassware==0:
                ball(iron,Vec3(px,1.27,pz),Vec3(.107,.081,.089),COPPER)
            elif brassware==1:
                var p=Vec3(px,1.16,pz)
                iron.add_cylinder(p,p+Vec3(0,.22,0),.066,.073,segments=8,color=OXIDE)
                rod(iron,p+Vec3(0,.22,0),p+Vec3(0,.25,0),.049,BRASS)
            else:
                block(wood,px,1.27,pz,.19,.17,.15,UInt32(0xffac8c5e)+UInt32(j%3)*0x00060704)
    for k in range(4):
        var px=x+Float32(2*(k%2)-1)*.90
        var pz=z+Float32(2*(k//2)-1)*2.27
        rod(iron,Vec3(px,.09,pz),Vec3(px,2.72,pz),.040,BRASS)
    var color=SAND if style%3==0 else (WINE if style%3==1 else UInt32(0xff93785a))
    # Two dealers have wound their canvas back to expose the counter.
    var depth=Float32(2.20 if style%3==0 else (1.36 if style%3==1 else .79))
    awning(cloth,x+side*1.02,z,side,4.92,3.13,depth,False,color)
    var xrail=x+side*(1.02-depth)
    rod(iron,Vec3(xrail,2.58,z-2.48),Vec3(xrail,2.58,z+2.48),.051,BRASS)
    for i in range(2):
        var zz=z+Float32(2*i-1)*2.25
        rod(iron,Vec3(x+side*.9,2.03,zz),Vec3(xrail,2.58,zz),.032,COPPER)
    # Shelves of coiled wire, pots and gear cases below the canopy.
    for level in range(2):
        var h=1.41+Float32(level)*.54
        block(wood,x+side*.71,h,z,.46,.072,4.40,WALNUT)
        for j in range(8):
            var zz=z+Float32(j)*.52-1.82
            var p=Vec3(x+side*.72,h+.039,zz)
            if (level+j+style)%3==0:
                iron.add_cylinder(p,p+Vec3(0,.23,0),.108,.142,segments=12,color=COPPER)
                iron.add_cylinder(p+Vec3(0,.23,0),p+Vec3(0,.25,0),.141,.12,segments=12,color=INK)
            else:
                block(wood,p.x,p.y+.125,p.z,.26,.25,.36,UInt32(0xff775841)+UInt32((j+style)%4)*0x00060604)
    lantern(iron,glow,front-side*.05,1.055,z+2.15)

def shipping_crate(mut timber:MeshBuilder,mut brass:MeshBuilder,x:Float32,z:Float32,w:Float32,h:Float32,side:Float32):
    var fx=x+side*w*.48
    for slat in range(4):
        var y=(Float32(slat)+.5)*h*.25
        block(timber,x,y,z,w,h*.226,.91,PINE if slat%2==0 else WALNUT)
    for i in range(2):
        var zz=z+(Float32(i)-.5)*.80
        block(timber,fx,.50*h,zz,.066,h,.072,STOCK_EDGE)
        for j in range(2):
            ball(brass,Vec3(fx+side*.036,.10*h+Float32(j)*.8*h,zz),Vec3(.015,.019,.019),COPPER)
    rod(timber,Vec3(fx,.075,z-.37),Vec3(fx,h-.075,z+.37),.032,STOCK_EDGE)

def merchant_fittings(mut timber:MeshBuilder,mut brass:MeshBuilder,mut lamps:MeshBuilder,side:Float32,z:Float32,style:Int):
    # A folded tarpaulin, market scale, crated spares and clerestory lights
    # give the open stalls the deep shelves and warm islands seen in the film.
    var x=side*5.16
    if side>0 and style==2:
        pass  # The weighmaster uses this bay for the rack and scale.
    elif style%2==0:
        shipping_crate(timber,brass,side*4.61,z-1.48,.89,.62,-side)
        shipping_crate(timber,brass,side*4.32,z-.52,.61,.42,-side)
    else:
        shipping_crate(timber,brass,side*4.61,z+1.13,.73,.82,-side)
        var base=Vec3(side*4.63,.02,z-.52)
        brass.add_cylinder(base,base+Vec3(0,.69,0),.23,.25,segments=16,color=OXIDE)
        for k in range(3):
            var p=base+Vec3(0,.105+.245*Float32(k),0)
            brass.add_cylinder(p,p+Vec3(0,.045,0),.257,.257,segments=16,color=COPPER)
    var foot=Vec3(x,1.056,z-1.03)
    brass.add_cylinder(foot,foot+Vec3(0,.10,0),.21,.17,segments=16,color=BRASS)
    rod(brass,foot+Vec3(0,.1,0),foot+Vec3(0,.57,0),.032,BRASS)
    rod(brass,foot+Vec3(0,.55,-.49),foot+Vec3(0,.55,.49),.020,BRASS)
    for k in range(2):
        var zz=Float32(2*k-1)*.41
        var mid=foot+Vec3(0,.29,zz)
        brass.add_cylinder(mid,mid+Vec3(0,.045,0),.10,.174,segments=12,color=COPPER)
        for j in range(2):
            rod(brass,mid+Vec3(0,.045,Float32(2*j-1)*.14),mid+Vec3(0,.27,0),.008,INK)
    # Bell-shaped copper reflector with a visible enamel underside.
    var p=Vec3(side*5.39,2.10,z+.98)
    rod(brass,p+Vec3(0,.14,0),p+Vec3(0,.68,0),.017,INK)
    brass.add_cylinder(p-Vec3(0,.045,0),p+Vec3(0,.17,0),.34,.070,segments=16,color=COPPER)
    lamps.add_cylinder(p-Vec3(0,.060,0),p-Vec3(0,.042,0),.30,.30,segments=16,color=IVORY)
    ball(lamps,p-Vec3(0,.069,0),Vec3(.060,.066,.060),IVORY)

def cabinet_display(mut display:MeshBuilder, mut brass:MeshBuilder,x:Float32,z:Float32,w:Float32,side:Float32):
    var p=Vec3(x,1.04,z-w*.5)
    var q=p+Vec3(0,0,w)
    quad(display,p,q,q+Vec3(0,1.50,0),p+Vec3(0,1.50,0),0xffffffff)
    for j in range(3):
        var dx=Float32(j)*.037
        block(brass,x-side*dx,2.57+dx,z,.14,.072,w+.12+dx,BRASS if j==1 else WALNUT)
    for j in range(2):
        var zz=z+Float32(2*j-1)*w*.51
        block(brass,x-side*.05,1.81,zz,.16,1.69,.12,IRON)

def market_passage(mut truss:MeshBuilder,mut trim:MeshBuilder,mut glow:MeshBuilder):
    # A market entrance made from two open bowstring trusses. The centre
    # remains transparent when the camera follows a walker through the portal.
    var z=Float32(-9.45)
    for side in range(2):
        var x=Float32(2*side-1)*2.80
        block(truss,x,.28,z,.40,.56,.44,IRON)
        for dz in range(2):
            rod(truss,Vec3(x,.45,z+Float32(dz)*.52),Vec3(x,3.67,z+Float32(dz)*.52),.09,IRON)
        block(trim,x,3.49,z+.27,.31,.24,.88,COPPER)
        lantern(truss,glow,x,2.67,z+.55)
    for k in range(2):
        var zz=z+Float32(k)*.52
        arch(truss,0,3.54,zz,2.81,1.18,.085,OXIDE)
        arch(trim,0,3.54,zz,2.81,.83,.040,BRASS)
        for j in range(1,14):
            var t=Float32(j)*PI/14
            var a=Vec3(2.81*cos(t),3.54+.83*sin(t),zz)
            var b=Vec3(2.81*cos(t+PI/14),3.54+1.18*sin(t+PI/14),zz)
            rod(truss,a,b,.027,IRON)
            if k==0:
                var p=Vec3(a.x,3.54+1.18*sin(t),zz)
                rod(truss,p,p+Vec3(0,0,.52),.024,IRON)

def bolt_rack(mut timber:MeshBuilder,mut brass:MeshBuilder,x:Float32,z:Float32):
    # A low display of brightly coloured winding bobbins sits beside the path.
    for tier in range(3):
        var base=Vec3(x+.15*Float32(tier),.30+Float32(tier)*.37,z)
        block(timber,base.x,base.y,z,1.11-.21*Float32(tier),.105,2.18,STOCK_EDGE)
        for j in range(6):
            var dz=Float32(j)*.33-.83
            var a=base+Vec3(-.28,.196,dz)
            var b=a+Vec3(.53,0,0)
            var col=SAND if (j+tier)%3==0 else (WINE if j%2==0 else OXIDE)
            brass.add_cylinder(a,b,.121,.121,segments=12,color=col)
            brass.add_cylinder(a-Vec3(.035,0,0),a,.145,.145,segments=12,color=BRASS)
            brass.add_cylinder(b,b+Vec3(.035,0,0),.145,.145,segments=12,color=PINE)
    for i in range(2):
        block(timber,x+.31,.57,z+Float32(2*i-1)*1.03,.10,1.17,.10,WALNUT)

def copper_bazaar(mut stage: Stage3D,cz: Float32) raises:
    floor_plane(stage,cz,"bazaar-setts","Bazaar basalt fan paving",.91)
    var wood=MeshBuilder()
    var iron=MeshBuilder()
    var shops=MeshBuilder(double_sided=True)
    var cabinets=MeshBuilder(double_sided=True)
    var cloth=MeshBuilder(double_sided=True)
    var glow=MeshBuilder()
    for i in range(2):
        var side=Float32(2*i-1)
        for j in range(3):
            var z=Float32(j-1)*6.34
            bazaar_stall(wood,iron,cloth,glow,side,z,i+j)
            merchant_fittings(wood,iron,glow,side,z,i+j)
            var bulb=Vec3(side*5.39,2.02,cz+z+.98)
            _=stage.spot_light(bulb,bulb+Vec3(side*.37,-1,.04),Vec3(1,.66,.37),25,4.9,24,53)
            cabinet_display(cabinets,iron,side*6.97,z,4.34,side)
            var a=Vec3(side*9.02,.15,z-3.13)
            var b=Vec3(side*9.02,.15,z+3.13)
            quad(shops,a,b,b+Vec3(0,3.23,0),a+Vec3(0,3.23,0),0xffc6a48c)
            block(wood,side*9.13,1.82,z,.18,3.64,6.34,WALNUT)
            block(iron,side*8.98,3.54,z,.40,.17,6.38,COPPER)
            block(wood,side*9.04,3.93,z,.26,.68,6.27,WINE)
            for k in range(4):
                var zz=z+Float32(k)*1.63-2.44
                block(iron,side*8.85,3.90,zz,.08,.45,1.23,BRASS)
                block(wood,side*8.79,3.90,zz,.045,.37,1.13,INK)
        # Slender brass trusses carry wires and stockyard lamps overhead.
        for j in range(5):
            var z=Float32(j-2)*4.35
            rod(iron,Vec3(side*8.33,.09,z),Vec3(side*8.33,4.61,z),.085,IRON)
    for i in range(2):
        var z=Float32(2*i-1)*8.56
        var last=Vec3(-8.33,4.61,z)
        for k in range(1,15):
            var t=Float32(k)/14
            var p=Vec3(-8.33+16.66*t,4.61-.59*sin(PI*t),z)
            rod(iron,last,p,.024,INK)
            if k%3==1:
                rod(iron,p,p-Vec3(0,.18,0),.013,BRASS)
                ball(glow,p-Vec3(0,.23,0),Vec3(.055,.083,.055),IVORY)
            last=p
    # Show the market's vaulted trade offices behind its last row of stalls.
    for i in range(2):
        var sign=Float32(2*i-1)
        var x=sign*6.15
        var a=Vec3(x-2.63,.10,-9.67)
        var b=a+Vec3(5.26,0,0)
        quad(shops,a,b,b+Vec3(0,3.26,0),a+Vec3(0,3.26,0),0xffd2b193)
        block(wood,x,3.54,-9.78,5.61,.43,.47,WINE)
        block(iron,x,3.34,-9.53,5.64,.065,.12,COPPER)
        for k in range(3):
            var px=x+Float32(k-1)*2.66
            block(wood,px,1.64,-9.48,.19,3.21,.24,WALNUT)
            block(iron,px,.28,-9.44,.23,.53,.28,BRASS)
        # Merchant's sign panel, copper roof coping and lit workshop gable.
        var p=Vec3(x-2.46,3.66,-9.76)
        var q=p+Vec3(4.92,0,0)
        quad(cabinets,p,q,q+Vec3(0,1.19,0),p+Vec3(0,1.19,0),0xffd5bb96)
        block(wood,x,4.98,-9.86,5.59,.22,.53,WALNUT)
        for j in range(5):
            var px=x-2.45+Float32(j)*1.225
            rod(iron,Vec3(px,3.64,-9.71),Vec3(px,4.90,-9.71),.055,OXIDE)
        for j in range(3):
            var px=x-1.52+Float32(j)*1.52
            block(glow,px,3.26,-9.48,1.07,.044,.06,IVORY)
    market_passage(iron,wood,glow)
    bolt_rack(wood,iron,-4.23,-3.23)
    build_factor(stage,cz)
    var pos=Vec3(0,0,cz)
    _=stage.add(wood^.finish(),mat_pbr(Vec3(.95,.90,.82),roughness=.76,albedo_tex=stage.load_texture(ROOT+"joinery-grain.jpg")),pos=pos,name="Copper Bazaar stalls and wares")
    _=stage.add(iron^.finish(),mat_pbr(Vec3(.93,.92,.84),roughness=.40,metallic=.59,albedo_tex=stage.load_texture(ROOT+"iron-wear.jpg")),pos=pos,name="Copper Bazaar brasswork")
    _=stage.add(cloth^.finish(),mat_pbr(Vec3(.94,.87,.78),roughness=.94,albedo_tex=stage.load_texture(ROOT+"market-twill.jpg")),pos=pos,name="Bazaar canvas and valances")
    var wares=mat_pbr(Vec3(1,.96,.88),roughness=.53,albedo_tex=stage.load_texture(ROOT+"brass-factors.jpg"))
    wares.asset.emissive=Vec3(.43,.30,.19)
    _=stage.add(cabinets^.finish(),wares,pos=pos,name="Illuminated brass factor cabinets")
    _=stage.add(shops^.finish(),mat_pbr(Vec3(1,.92,.86),roughness=.76,albedo_tex=stage.load_texture(ROOT+"seed-merchant.jpg")),pos=pos,name="Bazaar back shops")
    _=stage.add(glow^.finish(),mat_emissive(Vec3(1,.65,.30),3.7),pos=pos,cast_shadows=False,name="Bazaar market lanterns")

def jade_wall(mut tile: MeshBuilder, x: Float32,z: Float32,w: Float32,h: Float32):
    var a=Vec3(x,.03,z+w*.5)
    var b=Vec3(x,.03,z-w*.5)
    quad(tile,a,b,b+Vec3(0,h,0),a+Vec3(0,h,0),0xffffffff)

def arcade_shop(mut painted: MeshBuilder,mut metal: MeshBuilder,mut canvas: MeshBuilder,mut tiles: MeshBuilder,mut glazing: MeshBuilder,z: Float32):
    var x=Float32(7.90)
    jade_wall(tiles,x,z,5.78,5.08)
    block(painted,x-.15,1.63,z,.19,3.18,4.80,INK)
    for j in range(23):
        var h=.19+.119*Float32(j)
        block(painted,x-.27,h,z,.16,.091,4.51,UInt32(0xff663f42)+UInt32(j%3)*0x00030504)
    for j in range(2):
        var zz=z+Float32(2*j-1)*2.46
        block(metal,x-.21,2.38,zz,.38,4.76,.24,OXIDE)
        block(metal,x-.23,.32,zz,.47,.64,.42,INK)
        block(metal,x-.24,3.01,zz,.50,.16,.49,BRASS)
        rod(metal,Vec3(x-.31,2.74,zz),Vec3(x-1.21,2.39,zz),.029,BRASS)
    awning(canvas,x-.30,z,1,5.19,3.16,1.17,True,WINE)
    # Transom glass is recessed under the projecting cornice.
    block(painted,x-.12,4.04,z,.15,1.22,5.03,0xff948d73)
    for bay in range(3):
        var p=Vec3(x-.211,3.43,z+2.49-Float32(bay)*1.66)
        var q=p+Vec3(0,0,-1.64)
        quad(glazing,p,q,q+Vec3(0,1.18,0),p+Vec3(0,1.18,0),0xffcdb387)
        var apex=p+Vec3(-.05,.88,-.82)
        for bar in range(5):
            var t=PI*Float32(bar)/4
            rod(metal,apex,apex+Vec3(0,.27*sin(t),.76*cos(t)),.021,IRON)
    for j in range(7):
        var zz=z-2.49+Float32(j)*.83
        rod(metal,Vec3(x-.23,3.43,zz),Vec3(x-.23,4.68,zz),.035,IRON)
    block(metal,x-.17,4.82,z,.57,.25,5.64,OXIDE)
    block(metal,x-.49,4.79,z,.046,.06,5.64,BRASS)

def swan_mascot(mut ivory: MeshBuilder,mut metal: MeshBuilder, x: Float32,z: Float32):
    # Porcelain swan boat on a cast pedestal. The neck is a tapered cubic sweep.
    block(metal,x,.19,z,1.33,.36,2.86,IRON)
    block(metal,x,.43,z,1.18,.13,2.70,BRASS)
    ball(ivory,Vec3(x,.98,z),Vec3(.53,.43,1.10),IVORY)
    ball(metal,Vec3(x,1.28,z-.12),Vec3(.35,.083,.60),0xff78464d)
    for side in range(2):
        var s=Float32(2*side-1)
        for k in range(6):
            var t=Float32(k)/5
            var root=Vec3(x+s*(.34+.15*sin(t*PI)),1.11+.045*t,z+.30-.3*t)
            var tip=Vec3(x+s*.28,1.26+.26*t,z-.70-.41*t)
            ivory.add_cylinder(root,tip,.112,.012,segments=10,color=UInt32(0xffd3c8a6)+UInt32(k)*0x00030302)
    var a=Vec3(x,1.12,z+.66)
    var b=Vec3(x,1.55,z+1.27)
    var c=Vec3(x,2.19,z+.43)
    var d=Vec3(x,2.33,z+1.01)
    var start=ivory.mesh.vertex_count()
    for i in range(17):
        var t=Float32(i)/16
        var f=1-t
        var center=a*(f*f*f)+b*(3*f*f*t)+c*(3*f*t*t)+d*(t*t*t)
        var tangent=((b-a)*(f*f)+(c-b)*(2*t*f)+(d-c)*(t*t)).normalized()
        var across=Vec3(1,0,0)
        var bend=tangent.cross(across).normalized()
        for j in range(12):
            var theta=PI*Float32(j)/6
            var normal=across*cos(theta)+bend*sin(theta)
            var radius=.189-.088*t
            _=ivory.add_vertex(center+normal*radius,normal,Float32(j)/12,t,IVORY)
    for i in range(16):
        for j in range(12):
            var n=start+i*12+j
            var other=start+i*12+(j+1)%12
            ivory.add_quad(n,other,other+12,n+12)
    ball(ivory,d,Vec3(.141,.145,.195),IVORY)
    metal.add_cylinder(d+Vec3(0,-.014,.135),d+Vec3(0,-.072,.395),.10,.020,segments=10,color=0xffac7b4d)
    for side in range(2):
        ball(metal,d+Vec3(Float32(2*side-1)*.132,.034,.064),Vec3(.018,.029,.026),INK)

def ticket_office(mut metal: MeshBuilder,mut wall: MeshBuilder,mut warm: MeshBuilder,mut pane: MeshBuilder,z: Float32):
    var x=Float32(-7.70)
    block(wall,x,1.18,z,1.96,2.35,3.14,WALNUT)
    block(wall,x+.97,1.31,z,.10,1.11,2.72,INK)
    var a=Vec3(x+1.033,.81,z-1.20)
    var b=a+Vec3(0,0,2.40)
    quad(pane,a,b,b+Vec3(0,.98,0),a+Vec3(0,.98,0),0xffd8c4aa)
    for j in range(4):
        rod(metal,a+Vec3(.016,0,Float32(j)*.80),a+Vec3(.016,.98,Float32(j)*.80),.027,BRASS)
    block(metal,x+1.16,.78,z,.42,.093,2.65,BRASS)
    block(metal,x,2.38,z,2.20,.16,3.42,OXIDE)
    block(warm,x+1.03,1.97,z,.06,.06,2.35,IVORY)
    for j in range(10):
        var zz=z-1.64+Float32(j)*.36
        rod(metal,Vec3(x+1.04,2.44,zz),Vec3(x+1.04,3.15,zz),.030,BRASS)
    rod(metal,Vec3(x+1.04,3.16,z-1.69),Vec3(x+1.04,3.16,z+1.69),.047,BRASS)

def theatre_ornament(mut wall:MeshBuilder,mut metal:MeshBuilder,mut glow:MeshBuilder,mut offices:MeshBuilder,x:Float32):
    var z=Float32(-9.17)
    var p=Vec3(x-2.05,.12,z)
    var q=p+Vec3(4.10,0,0)
    quad(offices,p,q,q+Vec3(0,2.87,0),p+Vec3(0,2.87,0),0xffffffff)
    # Fanned metal transoms and the cast base project out from the back-painted glass.
    for bay in range(2):
        var mid=x+Float32(2*bay-1)*1.02
        var base=Vec3(mid,2.14,z+.043)
        arch(metal,mid,2.15,z+.043,.84,.57,.032,BRASS)
        for j in range(5):
            var t=PI*Float32(j)/4
            rod(metal,base,base+Vec3(.84*cos(t),.57*sin(t),0),.018,OXIDE)
    for j in range(3):
        var px=x+Float32(j-1)*2.14
        block(wall,px,1.53,z-.04,.22,3.04,.26,PLUM)
        for k in range(3):
            var root=Vec3(px+Float32(k-1)*.058,.36,z+.106)
            rod(metal,root,root+Vec3(0,2.37,0),.020,BRASS)
        block(metal,px,.19,z+.02,.38,.38,.36,IRON)
        block(metal,px,2.82,z+.02,.38,.14,.36,BRASS)
    block(metal,x,3.28,z-.08,4.64,.24,.42,OXIDE)
    block(wall,x,3.84,z-.21,5.44,1.12,.47,WINE)
    for j in range(3):
        var px=x+Float32(j-1)*1.54
        var root=Vec3(px,3.76,z+.075)
        arch(metal,px,3.76,root.z,.59,.33,.032,BRASS)
        block(metal,px,3.52,root.z,1.31,.044,.07,BRASS)
    for j in range(2):
        var xx=x+Float32(2*j-1)*2.39
        lantern(metal,glow,xx,1.85,z+.14)

def arcade_drain(mut metal:MeshBuilder,x:Float32):
    # Heel-safe linear grilles set into the low kerb by the shopfront.
    for j in range(9):
        var z=Float32(j-4)*2.06
        block(metal,x,.016,z,.31,.031,1.97,INK)
        for i in range(11):
            var zz=z-.86+Float32(i)*.173
            block(metal,x,.039,zz,.23,.022,.045,OXIDE)
        rod(metal,Vec3(x-.158,.048,z-.99),Vec3(x-.158,.048,z+.99),.017,BRASS)

def theatre_balcony(mut walls:MeshBuilder,mut rails:MeshBuilder,mut growth:MeshBuilder):
    # Iron balcony with a fluted apron and plants climbing down the pilasters.
    for j in range(3):
        var z=Float32(j-1)*5.97
        var x=Float32(7.46)
        block(walls,x+.34,5.03,z,.91,.26,5.92,OXIDE)
        for bay in range(3):
            var zz=z+Float32(bay-1)*1.89
            block(rails,x-.14,4.92,zz,.23,.12,1.71,BRASS)
            for k in range(2):
                var a=Vec3(x+.34,4.45,zz+Float32(2*k-1)*.68)
                rod(rails,a,a+Vec3(-.66,.58,0),.052,OXIDE)
        for k in range(19):
            var zz=z-2.89+Float32(k)*.32
            var root=Vec3(x-.10,5.17,zz)
            rod(rails,root,root+Vec3(0,.73,0),.025,IRON)
            if k%3!=1: continue
            ball(rails,root+Vec3(0,.58,0),Vec3(.072,.077,.059),BRASS)
        rod(rails,Vec3(x-.10,5.93,z-2.99),Vec3(x-.10,5.93,z+2.99),.055,BRASS)
        for k in range(6):
            var seed=13*j+3*k+1
            var root=Vec3(x-.18,5.30,z-2.46+.91*Float32(k))
            var prev=root
            var reach=.5+1.25*variation(seed,2)
            for row in range(6):
                var t=Float32(row+1)/6
                var p=root+Vec3(-.12*t,-reach*t,.21*sin(4*t+Float32(seed)))
                rod(walls,prev,p,.012,WALNUT)
                prev=p
                var angle=Float32(row)*2.40+.84*Float32(seed)
                leaf(growth,p,angle,.30+.12*variation(seed,row),-.20,.072,.21,.40,3+(seed+row)%2,0xffb4c69a,3)
    for j in range(20):
        var seed=j+61
        var p=Vec3(4.59+.53*variation(seed,1),.043,-8.8+17.6*variation(seed,2))
        leaf(growth,p,6.28*variation(seed,3),.17,.016,.018,.11,.4,3+seed%2,0xffae9c72,3)

def lantern_arcade(mut stage: Stage3D,cz: Float32) raises:
    floor_plane(stage,cz,"arcade-flags","Lantern Arcade inlaid limestone",.79)
    var structure=MeshBuilder()
    var offices=MeshBuilder(double_sided=True)
    var growth=MeshBuilder(double_sided=True)
    var metal=MeshBuilder()
    var canvas=MeshBuilder(double_sided=True)
    var tiles=MeshBuilder(double_sided=True)
    var swan=MeshBuilder()
    var lettering=MeshBuilder(double_sided=True)
    var glazing=MeshBuilder(double_sided=True)
    var warm=MeshBuilder()
    var cool=MeshBuilder()
    for k in range(2):
        arcade_shop(structure,metal,canvas,tiles,glazing,Float32(k)*6.02+.22)
        ticket_office(metal,structure,warm,glazing,Float32(k)*7.31-3.52)
    var z=Float32(-6.04)
    jade_wall(tiles,7.90,z,6.0,5.48)
    block(metal,7.68,2.50,z,.27,4.96,4.40,OXIDE)
    jade_wall(tiles,7.52,z,4.05,4.64)
    swan_mascot(swan,metal,6.77,z)
    block(metal,7.44,3.06,z,.20,.24,3.22,IRON)
    block(cool,7.331,3.04,z,.063,.103,2.96,IVORY)
    var a=Vec3(7.39,3.46,z+1.98)
    var b=Vec3(7.39,3.46,z-1.98)
    quad(lettering,a,b,b+Vec3(0,.85,0),a+Vec3(0,.85,0),0xffffffff)
    for j in range(5):
        var zz= -8.95+Float32(j)*4.40
        block(structure,-9.21,1.54,zz,.32,3.06,4.42,PLUM)
        lantern(metal,warm,-8.88,1.81,zz)
    theatre_balcony(structure,metal,growth)
    arcade_drain(metal,4.87)
    arcade_drain(metal,-5.03)
    # A row of caged footlights grazes the shutters, as in the video.
    for j in range(4):
        var zz=Float32(j)*3.14-2.28
        var base=Vec3(7.19,.055,zz)
        metal.add_cylinder(base,base+Vec3(0,.13,0),.16,.14,segments=12,color=BRASS)
        warm.add_cylinder(base+Vec3(0,.131,0),base+Vec3(0,.148,0),.107,.107,segments=10,color=IVORY)
    for j in range(2):
        var zz=Float32(j)*7.31-3.52
        var p=Vec3(-6.62,.81,zz-1.20)
        var q=p+Vec3(0,0,2.40)
        quad(offices,p,q,q+Vec3(0,.98,0),p+Vec3(0,.98,0),0xffeed8c2)
    # Recessed exit-side ticket windows give the theatre a real rear facade.
    for side in range(2):
        var x=Float32(2*side-1)*6.19
        var a=Vec3(x-2.72,.03,-9.69)
        var b=a+Vec3(5.44,0,0)
        quad(tiles,a,b,b+Vec3(0,4.15,0),a+Vec3(0,4.15,0),0xffbcc9c3)
        block(structure,x,1.57,-9.49,3.96,2.52,.25,PLUM)
        block(metal,x,.83,-9.26,4.10,.10,.56,BRASS)
        for j in range(3):
            var px=x-1.83+Float32(j)*1.22
            var p=Vec3(px,.89,-9.33)
            var q=p+Vec3(1.14,0,0)
            quad(glazing,p,q,q+Vec3(0,1.51,0),p+Vec3(0,1.51,0),0xffb39a71)
            rod(metal,p+Vec3(.57,0,.015),p+Vec3(.57,1.51,.015),.031,BRASS)
        block(metal,x,3.15,-9.45,4.30,.13,.50,OXIDE)
        theatre_ornament(structure,metal,warm,offices,x)
    # Inscribed cast inspection plates sit flush with the paving.
    for j in range(3):
        var p=Vec3(Float32(2*(j%2)-1)*2.71,.003,Float32(j-1)*5.25)
        metal.add_cylinder(p,p+Vec3(0,.018,0),.34,.34,segments=28,color=IRON)
        for k in range(4):
            var dz=Float32(k)*.088-.132
            block(metal,p.x,.027,p.z+dz,.32,.012,.017,INK)
    build_projectionist(stage,cz)
    var pos=Vec3(0,0,cz)
    var leaves=mat_pbr(Vec3(.88,.94,.79),roughness=.77,albedo_tex=stage.load_texture(ROOT+"herbarium.png"))
    leaves.asset.alpha_cutoff=.33
    leaves.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(growth^.finish(),leaves,pos=pos,cast_shadows=False,name="Arcade balcony creepers")
    var tickets=mat_pbr(Vec3(1,.96,.87),roughness=.47,albedo_tex=stage.load_texture(ROOT+"box-office.jpg"))
    tickets.asset.emissive=Vec3(.38,.27,.18)
    _=stage.add(offices^.finish(),tickets,pos=pos,name="Gilt box office interiors")
    _=stage.add(structure^.finish(),mat_pbr(Vec3(.89,.87,.85),roughness=.65,albedo_tex=stage.load_texture(ROOT+"joinery-grain.jpg")),pos=pos,name="Arcade shutters and box offices")
    _=stage.add(metal^.finish(),mat_pbr(Vec3(.90,.92,.91),roughness=.41,metallic=.58,albedo_tex=stage.load_texture(ROOT+"iron-wear.jpg")),pos=pos,name="Arcade bronze trim")
    _=stage.add(canvas^.finish(),mat_pbr(Vec3(1,.93,.89),roughness=.89,albedo_tex=stage.load_texture(ROOT+"market-twill.jpg")),pos=pos,name="Arcade striped silk awnings")
    _=stage.add(tiles^.finish(),mat_pbr(Vec3(.99,1,.97),roughness=.32,albedo_tex=stage.load_texture(ROOT+"arcade-faience.jpg")),pos=pos,name="Glazed faience ticket hall")
    _=stage.add(swan^.finish(),mat_pbr(Vec3(.99,.96,.89),roughness=.28,clearcoat=.35),pos=pos,name="Ivory swan")
    _=stage.add(lettering^.finish(),mat_pbr(Vec3(1,.98,.90),roughness=.43,albedo_tex=stage.load_texture(ROOT+"swan-marquee.jpg")),pos=pos,name="Le Cygne marquee")
    _=stage.add(glazing^.finish(),mat_pbr(Vec3(.83,.78,.75),roughness=.25,albedo_tex=stage.load_texture(ROOT+"rolled-glass.jpg")),pos=pos,name="Box-office panes")
    _=stage.add(warm^.finish(),mat_emissive(Vec3(1,.68,.37),2.8),pos=pos,cast_shadows=False,name="Arcade warm practicals")
    _=stage.add(cool^.finish(),mat_emissive(Vec3(.60,.96,.92),3.9),pos=pos,cast_shadows=False,name="Swan niche fluorescent")
    _=stage.point_light(Vec3(6.65,2.88,cz+z+.22),Vec3(.50,.98,.85),32,5.8)
    _=stage.point_light(Vec3(5.62,2.23,cz+1.8),Vec3(1,.59,.35),22,6.2)
