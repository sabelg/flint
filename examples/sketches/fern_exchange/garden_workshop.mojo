"""The garden's mobile irrigator and the induction gallery's contact tester."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from workshop_finish import chassis_contact, service_enamel
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from craft import block, quad, rod, PI
from machines import decal, casing, cylinder, rail, CREAM, RUBBER, STEEL, COPPER, GRAPHITE

comptime SAGE=UInt32(0xff637d68)
comptime BRASS=UInt32(0xffbc955d)
comptime ENAMEL=UInt32(0xffd8cbb0)
comptime RED=UInt32(0xffad614e)
comptime PETROL=UInt32(0xff466267)
comptime VIOLET=UInt32(0xffa9a3b9)

def undercarriage(mut body:MeshBuilder, length:Float32, paint:UInt32):
    casing(body,0,.37,0,1.04,.27,length,.14,.04,GRAPHITE)
    casing(body,0,.53,0,1.12,.14,length+.07,.13,.03,paint)
    for side in range(2):
        var s=Float32(2*side-1)
        for axle in range(2):
            var z=Float32(2*axle-1)*(length*.33)
            var hub=Vec3(s*.54,.22,z)
            cylinder(body,hub-Vec3(s*.11,0,0),hub+Vec3(s*.12,0,0),.218,RUBBER,16)
            cylinder(body,hub+Vec3(s*.123,0,0),hub+Vec3(s*.138,0,0),.157,paint,12)
            cylinder(body,hub+Vec3(s*.14,0,0),hub+Vec3(s*.164,0,0),.067,STEEL,8)
            for k in range(5):
                var a=Float32(k)*PI*.4
                var nut=hub+Vec3(s*.14,.111*cos(a),.111*sin(a))
                cylinder(body,nut,nut+Vec3(s*.015,0,0),.018,BRASS,5)
            block(body,hub.x,.441,z,.28,.068,.48,paint)
            rod(body,Vec3(s*.44,.55,z*.79),hub,.058,STEEL)
        var nose=Vec3(s*.46,.39,length*.49)
        rail(body,nose,nose+Vec3(s*.13,0,.23),Vec3(s*.23,.41,length*.5+.15),.033,STEEL)

def optic_mask(mut face:MeshBuilder,wide:Float32,paint:UInt32,glass:UInt32):
    # Recessed binocular sockets, lenses and integral rain brow, front along +Z.
    casing(face,0,.037,0,wide,.216,.214,.076,.030,paint)
    casing(face,0,.028,.079,wide-.035,.158,.112,.051,.017,RUBBER)
    for i in range(2):
        var eye=Vec3(Float32(2*i-1)*(wide*.229),.030,.134)
        cylinder(face,eye,eye+Vec3(0,0,.023),.073,STEEL,12)
        cylinder(face,eye+Vec3(0,0,.024),eye+Vec3(0,0,.038),.056,glass,12)
        cylinder(face,eye+Vec3(0,0,.039),eye+Vec3(0,0,.043),.023,GRAPHITE,10)
        var glint=eye+Vec3(-.014,.021,.044)
        cylinder(face,glint,glint+Vec3(0,0,.005),.013,0xffe3f4d5,7)
    casing(face,0,.134,.038,wide+.038,.043,.276,.048,.011,paint)

def garden_mechanisms(mut stage:Stage3D,mut body:MeshBuilder,pos:Vec3) raises:
    var metal=mat_pbr(Vec3(.94,.93,.85),roughness=.38,metallic=.49)
    var face=MeshBuilder()
    var shutter=MeshBuilder()
    var face_pivot=Vec3(0,1.39,.51)
    cylinder(body,face_pivot-Vec3(0,.307,0),face_pivot,.081,STEEL,12)
    for k in range(4):
        var seal=face_pivot-Vec3(0,.036+.043*Float32(k),0)
        cylinder(body,seal,seal+Vec3(0,.019,0),.105,GRAPHITE,12)
    cylinder(face,Vec3(0,-.048,0),Vec3(0,.012,0),.10,BRASS,12)
    optic_mask(face,.445,ENAMEL,0xffc3e6c7)
    for i in range(2):
        var s=Float32(2*i-1)
        casing(shutter,s*.102,.001,0,.140,.095,.019,.014,.004,SAGE)
    _=stage.add(face^.finish(),metal,pos=pos+face_pivot,name="Irrigator lookout")
    _=stage.add(shutter^.finish(),metal,pos=pos+face_pivot+Vec3(0,.131,.186),name="Irrigator shade lids")
    # The eccentric drives a real crosshead fixed on the axis of the barrel.
    var linkage=MeshBuilder()
    var piston=MeshBuilder()
    var axis=Vec3(0,0,1)
    var knuckle=Vec3(-.609,.77,.18)
    for j in range(2):
        var z=.27*Float32(j)
        cylinder(linkage,Vec3(-.028,0,z),Vec3(.028,0,z),.048,BRASS,10)
        cylinder(linkage,Vec3(-.035,0,z),Vec3(-.029,0,z),.024,GRAPHITE,8)
    rod(linkage,Vec3(0,0,0),Vec3(0,0,.27),.027,STEEL)
    cylinder(piston,Vec3(0,0,-.025),Vec3(0,0,.267),.037,STEEL,10)
    casing(piston,0,0,0,.082,.084,.084,.024,.009,RED)
    var barrel=knuckle+axis*.395
    cylinder(body,barrel,barrel+axis*.176,.078,SAGE,12)
    for k in range(4):
        var collar=barrel+axis*(.050*Float32(k))
        cylinder(body,collar,collar+axis*.016,.093,BRASS,12)
    rod(body,barrel+axis*.1,Vec3(-.36,.57,.62),.055,GRAPHITE)
    _=stage.add(linkage^.finish(),metal,pos=pos+knuckle+Vec3(0,.09,0),name="Irrigator connecting rod")
    _=stage.add(piston^.finish(),metal,pos=pos+knuckle+axis*.255,name="Irrigator crosshead")
    # Bourdon gauge and external sight tube make water pressure and fill level readable.
    var dial=Vec3(-.31,1.17,.56)
    rod(body,dial-Vec3(0,.13,.1),dial,.036,COPPER)
    cylinder(body,dial,dial+axis*.052,.113,BRASS,16)
    cylinder(body,dial+axis*.053,dial+axis*.060,.097,ENAMEL,16)
    for k in range(8):
        var a=.26+Float32(k)*.375
        var radial=Vec3(cos(a),sin(a),0)
        rod(body,dial+axis*.061+radial*.064,dial+axis*.061+radial*.085,.006,RED if k==0 else GRAPHITE)
    var hand=MeshBuilder()
    rod(hand,Vec3(-.020,0,0),Vec3(.075,0,0),.009,RED)
    _=stage.add(hand^.finish(),metal,pos=pos+dial+axis*.065,name="Irrigator pressure needle")
    var glass=Vec3(.24,.67,.686)
    rod(body,glass,glass+Vec3(0,.398,0),.022,0xff91a8a4)
    rod(body,glass,glass+Vec3(0,.225,0),.025,0xff477b73)
    # Low guard keeps branches off the fragile glass. Open ends reveal the fittings.
    rod(body,glass+Vec3(.045,0,-.023),glass+Vec3(.045,.398,-.023),.015,STEEL)
    for k in range(2):
        var fitting=glass+Vec3(0,.395*Float32(k),0)
        rod(body,fitting-Vec3(0,0,.090),fitting,.044,BRASS)
    var beads=MeshBuilder()
    var splash=MeshBuilder()
    for j in range(7):
        var spread=Float32(j-3)*.071
        beads.add_ellipsoid(Vec3(spread,.008*cos(Float32(j)*4),0),Vec3(.017,.017,.055),rings=3,segments=6,color=0xffd8eee2)
        var a=Float32(j)*.898
        var radial=Vec3(cos(a),0,sin(a))
        rod(splash,radial*.06,radial*(.13+.035*sin(a*3))+Vec3(0,.072+.045*cos(a*2),0),.015,0xffaecac4)
    var wet=mat_pbr(Vec3(.74,.90,.89),roughness=.18,opacity=.74)
    _=stage.add(beads^.finish(),wet,pos=pos+Vec3(0,1.73,-.94),cast_shadows=False,name="Irrigator spray beads")
    _=stage.add(splash^.finish(),wet,pos=pos+Vec3(-1.25,.37,-3.87),cast_shadows=False,name="Irrigator bed splash")

def junction_mechanisms(mut stage:Stage3D,mut body:MeshBuilder,mut box:MeshBuilder,mut carriage:MeshBuilder,pos:Vec3) raises:
    var metal=mat_pbr(Vec3(.96,.94,.89),roughness=.37,metallic=.54)
    var face=MeshBuilder()
    var head=Vec3(.124,1.117,.282)
    cylinder(body,head-Vec3(0,.18,0),head,.078,GRAPHITE,12)
    cylinder(body,head-Vec3(0,.07,0),head,.091,BRASS,12)
    optic_mask(face,.391,ENAMEL,0xffc2e2eb)
    _=stage.add(face^.finish(),metal,pos=pos+head,name="Tester reading optics")
    # Protective standoff contacts the ceramic skirt before the pin reaches copper.
    var shroud=MeshBuilder()
    for j in range(3):
        var a=Float32(j)*2*PI/3
        var radial=Vec3(.094*cos(a),.094*sin(a),0)
        rod(shroud,radial+Vec3(0,0,.135),radial,.014,BRASS)
        cylinder(shroud,radial,radial-Vec3(0,0,.027),.020,0xffded4bc,8)
    var spring=MeshBuilder()
    for k in range(28):
        var t=Float32(k)/28
        var u=Float32(k+1)/28
        var a=Vec3(.069*cos(8*PI*t),.069*sin(8*PI*t),.147*t)
        var b=Vec3(.069*cos(8*PI*u),.069*sin(8*PI*u),.147*u)
        rod(spring,a,b,.009,COPPER)
    _=stage.add(shroud^.finish(),metal,pos=pos+Vec3(0,1.03,-.969),name="Tester porcelain guard")
    _=stage.add(spring^.finish(),metal,pos=pos+Vec3(0,1.03,-.949),name="Tester return spring")
    # Two equal-radius sheave runs counterbalance the heavy head during indexing.
    var pulley=MeshBuilder()
    var balance=MeshBuilder()
    var pivot=Vec3(-.47,2.055,-.34)
    cylinder(body,pivot-Vec3(.026,0,0),pivot+Vec3(.107,0,0),.046,STEEL,10)
    cylinder(pulley,Vec3(-.026,0,0),Vec3(.026,0,0),.124,GRAPHITE,14)
    for k in range(3):
        var a=Float32(k)*2*PI/3
        rod(pulley,Vec3(-.029,0,0),Vec3(-.029,.095*cos(a),.095*sin(a)),.013,BRASS)
    # Top ends stay on the sheave. Stroke scales the free length to each clevis.
    var outward=MeshBuilder()
    var inward=MeshBuilder()
    cylinder(outward,Vec3(0,-1,0),Vec3(0,0,0),.012,STEEL,6)
    cylinder(inward,Vec3(0,-1,0),Vec3(0,0,0),.012,STEEL,6)
    _=stage.add(outward^.finish(),metal,pos=pos+pivot+Vec3(0,0,-.116),scale=Vec3(1,.988,1),name="Tester lift cable")
    _=stage.add(inward^.finish(),metal,pos=pos+pivot+Vec3(0,0,.116),scale=Vec3(1,.153,1),name="Tester balance cable")
    rail(body,Vec3(-.51,2.04,-.51),Vec3(-.57,2.34,-.33),Vec3(-.51,2.04,-.17),.020,BRASS)
    casing(balance,0,0,0,.121,.257,.147,.025,.013,GRAPHITE)
    for k in range(3): block(balance,0,.078-.058*Float32(k),0,.131,.021,.149,BRASS)
    rod(carriage,Vec3(-.37,.037,0),Vec3(-.47,.037,-.116),.031,STEEL)
    _=stage.add(balance^.finish(),metal,pos=pos+Vec3(-.47,1.775,-.224),name="Tester counterweight")
    _=stage.add(pulley^.finish(),metal,pos=pos+pivot,name="Tester crown sheave")
    # Tap fiducials read through a pointer carried by the lift, even when power is off.
    rod(body,Vec3(-.37,.80,-.34),Vec3(-.405,.93,-.694),.025,STEEL)
    rod(body,Vec3(-.37,1.96,-.34),Vec3(-.405,1.86,-.694),.025,STEEL)
    block(body,-.405,1.39,-.694,.068,.986,.037,CREAM)
    for j in range(9):
        var y=1.03+.09*Float32(j)
        var tick:Float32=.031
        if j%4==0: tick=.056
        block(body,-.412,y,-.671,tick,.016,.013,GRAPHITE)
    var pointer=Vec3(-.366,.001,-.174)
    rod(carriage,Vec3(-.32,0,0),pointer,.025,BRASS)
    rod(carriage,pointer,pointer+Vec3(0,0,-.130),.019,RED)
    # Ground braid, eye terminals and insulated clamp at the foot of the bus.
    var lug=Vec3(-.33,.60,-1.42)
    cylinder(box,lug,lug+Vec3(0,0,.044),.070,BRASS,10)
    for i in range(2):
        var d=Float32(i)*.019
        rail(box,lug+Vec3(d,0,.047),Vec3(-.57+d,-.14,-1.07),Vec3(-.31+d,-.26,-.87),.015,COPPER)
    block(box,-.31,-.24,-.87,.098,.061,.086,STEEL)
    # Meter pigtail and strain-relief boots route the low-voltage signal into the chassis.
    rail(body,Vec3(-.31,.93,.358),Vec3(-.52,.71,.532),Vec3(-.28,.69,.448),.016,RUBBER)
    var beacon=MeshBuilder()
    cylinder(body,Vec3(.355,1.979,-1.43),Vec3(.355,2.097,-1.43),.062,GRAPHITE,10)
    cylinder(beacon,Vec3(0,0,0),Vec3(0,.088,0),.051,0xffdfad6e,10)
    _=stage.add(beacon^.finish(),mat_emissive(Vec3(1,.62,.28),1.2),pos=pos+Vec3(.355,2.099,-1.43),cast_shadows=False,name="Tester index beacon")

def garden_irrigator(mut stage:Stage3D,cz:Float32) raises:
    var pos=Vec3(-4.62,0,cz-3.22)
    var body=MeshBuilder()
    var boom=MeshBuilder()
    var flow=MeshBuilder(double_sided=True)
    var crank=MeshBuilder()
    var eyes=MeshBuilder()
    chassis_contact(stage,pos,.54,.475)
    undercarriage(body,1.44,SAGE)
    garden_mechanisms(stage,body,pos)
    # A horizontal pressure vessel, riveted saddle straps and separate suction strainer.
    var axis=Vec3(0,0,1)
    var front=Vec3(0,.88,-.58)
    cylinder(body,front,front+axis*1.16,.36,SAGE,20)
    for side in range(2):
        var s=Float32(2*side-1)
        var cap=Vec3(0,.88,s*.58)
        body.add_ellipsoid(cap,Vec3(.359,.359,.117),rings=5,segments=16,color=SAGE)
        cylinder(body,cap-axis*.025,cap+axis*.025,.375,STEEL,18)
        var strap=Vec3(0,.88,s*.33)
        cylinder(body,strap-axis*.042,strap+axis*.042,.372,BRASS,18)
        for j in range(6):
            var a=Float32(j)*PI/3
            var nut=cap+Vec3(.292*cos(a),.292*sin(a),s*.069)
            cylinder(body,nut,nut+Vec3(0,0,s*.028),.024,BRASS,6)
    var cap=Vec3(0,1.19,.30)
    cylinder(body,cap,cap+Vec3(0,.106,0),.128,GRAPHITE,10)
    cylinder(body,cap+Vec3(0,.107,0),cap+Vec3(0,.143,0),.165,BRASS,12)
    block(body,-.35,.76,.19,.23,.25,.66,ENAMEL)
    for k in range(7):
        block(body,-.472,.78,-.06+Float32(k)*.075,.022,.13,.037,GRAPHITE)
    rail(body,Vec3(.28,.78,.50),Vec3(.78,.67,.68),Vec3(.48,.60,-.31),.044,RUBBER)
    rail(body,Vec3(.30,.82,-.48),Vec3(.54,1.09,-.72),Vec3(0,1.27,-.16),.043,COPPER)
    var pivot=Vec3(0,1.28,-.13)
    cylinder(body,pivot-Vec3(0,.16,0),pivot,.16,GRAPHITE,16)
    cylinder(boom,Vec3(0,0,0),Vec3(0,.10,0),.149,BRASS,14)
    casing(boom,0,.11,-.06,.445,.077,.424,.059,.016,GRAPHITE)
    casing(boom,0,.176,-.06,.44,.178,.42,.064,.021,ENAMEL)
    for j in range(2):
        var side=Float32(2*j-1)
        var pin=Vec3(side*.217,.183,-.086)
        cylinder(boom,pin,pin+Vec3(side*.018,0,0),.071,SAGE,12)
        cylinder(boom,pin+Vec3(side*.019,0,0),pin+Vec3(side*.036,0,0),.036,BRASS,6)
        rail(boom,Vec3(side*.14,.252,.109),Vec3(side*.15,.403,.080),Vec3(side*.14,.252,-.073),.017,STEEL)
    # A photoelectric rangefinder shares the hose turret. The rose follows its line of aim.
    block(boom,0,.195,-.275,.33,.103,.04,RUBBER)
    for j in range(2):
        var lens=Vec3(Float32(2*j-1)*.109,.195,-.300)
        cylinder(boom,lens,lens-Vec3(0,0,.026),.043,STEEL,12)
        cylinder(eyes,lens-Vec3(0,0,.027),lens-Vec3(0,0,.036),.031,0xffb6dacf,10)
    var socket=Vec3(0,.218,-.28)
    var tip=Vec3(0,.45,-.81)
    cylinder(boom,socket,tip,.075,COPPER,12)
    var dir=(tip-socket).normalized()
    for j in range(3):
        var sleeve=socket+(tip-socket)*Float32(j)*.42
        cylinder(boom,sleeve-dir*.024,sleeve+dir*.024,.089,BRASS,10)
    boom.add_cylinder(tip-dir*.11,tip,.096,.152,segments=14,color=BRASS)
    cylinder(boom,tip,tip+dir*.012,.146,ENAMEL,14)
    for jet in range(7):
        # Broken strands leave seven individual apertures and fall into the planted bed.
        var spread=Float32(jet-3)/3
        var first=tip+dir*.015+Vec3(spread*.113,0,0)
        cylinder(boom,first,first+dir*.006,.016,GRAPHITE,6)
        for j in range(14):
            var t=Float32(j)/14
            var u=Float32(j+1)/14
            if j>5 and (j+jet)%4==0: continue
            var a=first+Vec3(spread*.45*t,1.39*t-2.74*t*t,-3.13*t)
            var b=first+Vec3(spread*.45*u,1.39*u-2.74*u*u,-3.13*u)
            var half=Vec3(.011+.011*t,0,0)
            quad(flow,a-half,b-half,b+half,a+half,0xffd2e7dc)
    # Asymmetric crank is keyed to a side-mounted pump shaft.
    cylinder(crank,Vec3(-.037,0,0),Vec3(.037,0,0),.087,GRAPHITE,12)
    for j in range(3):
        var a=Float32(j)*PI*2/3
        var end=Vec3(0,.164*cos(a),.164*sin(a))
        rod(crank,Vec3(0,0,0),end,.032,BRASS)
        var b=a+PI*2/3
        for k in range(4):
            var v=a+(b-a)*Float32(k)/4
            var w=a+(b-a)*Float32(k+1)/4
            rod(crank,Vec3(0,.164*cos(v),.164*sin(v)),Vec3(0,.164*cos(w),.164*sin(w)),.024,RED)
    cylinder(crank,Vec3(-.081,.09,0),Vec3(.052,.09,0),.035,BRASS,8)
    var plates=MeshBuilder(double_sided=True)
    block(body,0,.88,.68,.52,.16,.050,GRAPHITE)
    decal(plates,Vec3(0,.88,.707),Vec3(.252,0,0),Vec3(0,.076,0),.002,.004,.998,.496)
    var labels=mat_pbr(Vec3(1,.96,.90),roughness=.46,metallic=.20,albedo_tex=stage.load_texture("examples/sketches/fern_exchange/garden-service-plates.jpg"))
    _=stage.add(plates^.finish(),labels,pos=pos,cast_shadows=False,name="Irrigator service plate")
    _=stage.add(body^.finish(),service_enamel(stage,Vec3(.97,.97,.91)),pos=pos,name="Wheel Garden irrigator")
    _=stage.add(boom^.finish(),mat_pbr(Vec3(1,.96,.89),roughness=.32,metallic=.47),pos=pos+pivot,rot_deg=Vec3(0,18,0),name="Irrigator spray turret")
    _=stage.add(eyes^.finish(),mat_emissive(Vec3(.69,.92,.78),1.3),pos=pos+pivot,rot_deg=Vec3(0,18,0),cast_shadows=False,name="Irrigator rangefinder")
    var spray=mat_pbr(Vec3(.72,.86,.84),roughness=.23,opacity=.64)
    spray.asset.emissive=Vec3(.29,.38,.34)
    _=stage.add(flow^.finish(),spray,pos=pos+pivot,rot_deg=Vec3(0,18,0),cast_shadows=False,name="Irrigator water fan")
    _=stage.add(crank^.finish(),mat_pbr(Vec3(.96,.92,.81),roughness=.4,metallic=.5),pos=pos+Vec3(-.54,.77,.18),name="Irrigator pump flywheel")

def junction_tester(mut stage:Stage3D,cz:Float32) raises:
    var pos=Vec3(4.94,.38,cz+1.77)
    var body=MeshBuilder()
    var box=MeshBuilder()
    var carriage=MeshBuilder()
    var ram=MeshBuilder()
    var indicators=MeshBuilder()
    var needle=MeshBuilder()
    chassis_contact(stage,pos,.54,.281)
    undercarriage(body,.85,PETROL)
    junction_mechanisms(stage,body,box,carriage,pos)
    casing(body,0,.74,.075,.99,.42,.72,.102,.037,ENAMEL)
    for s0 in range(2):
        var s=Float32(2*s0-1)
        block(body,s*.511,.74,.065,.049,.27,.46,PETROL)
        for k in range(4):
            block(body,s*.541,.73,-.079+Float32(k)*.081,.014,.13,.036,GRAPHITE)
        var base=Vec3(s*.37,.58,-.34)
        cylinder(body,base,base+Vec3(0,1.44,0),.058,STEEL,10)
        cylinder(body,base,base+Vec3(0,.3,0),.089,PETROL,10)
        rail(body,Vec3(s*.35,.96,.31),Vec3(s*.39,1.1,.57),Vec3(s*.43,.70,.45),.026,COPPER)
    block(body,0,2.027,-.34,.88,.108,.19,GRAPHITE)
    cylinder(body,Vec3(0,.65,-.31),Vec3(0,2.034,-.31),.074,BRASS,10)
    # The carriage indexes over three ceramic contacts. A sprung ram then seats the probe.
    casing(carriage,0,0,.023,.90,.29,.43,.074,.023,PETROL)
    block(carriage,0,.10,.239,.66,.134,.050,ENAMEL)
    for s0 in range(2):
        var s=Float32(2*s0-1)
        cylinder(carriage,Vec3(s*.37,-.20,0),Vec3(s*.37,.20,0),.088,GRAPHITE,10)
        cylinder(carriage,Vec3(s*.253,.045,.25),Vec3(s*.253,.045,.292),.072,BRASS,12)
        cylinder(carriage,Vec3(s*.253,.045,.293),Vec3(s*.253,.045,.298),.055,0xff94b7a7,12)
    cylinder(carriage,Vec3(0,0,.15),Vec3(0,0,-.405),.119,GRAPHITE,14)
    for k in range(4):
        var z=-.17-.056*Float32(k)
        cylinder(carriage,Vec3(0,0,z),Vec3(0,0,z-.025),.135,STEEL,12)
    cylinder(ram,Vec3(0,0,.40),Vec3(0,0,-.08),.055,STEEL,12)
    cylinder(ram,Vec3(0,0,-.08),Vec3(0,0,-.16),.088,RED,12)
    ram.add_cylinder(Vec3(0,0,-.16),Vec3(0,0,-.225),.071,.036,segments=10,color=COPPER)
    # A floor-mounted test rack connects by copper bus to the winding head below the gallery.
    var rack=Vec3(0,0,-1.55)
    for s0 in range(2):
        var s=Float32(2*s0-1)
        block(box,s*.34,.95,rack.z,.083,2.34,.15,GRAPHITE)
        rod(box,Vec3(s*.34,.40,rack.z),Vec3(s*.34,-.2,-.77),.064,STEEL)
    block(box,0,1.49,rack.z,.83,1.31,.205,PETROL)
    for k in range(3):
        var y=1.03+.36*Float32(k)
        var bezel=Vec3(-.26,y,rack.z+.112)
        cylinder(box,bezel,bezel+Vec3(0,0,.014),.083,GRAPHITE,12)
        cylinder(box,bezel+Vec3(0,0,.014),bezel+Vec3(0,0,.021),.061,0xff426159,12)
        for ring in range(3):
            var p=Vec3(0,y,rack.z+.117+.062*Float32(ring))
            cylinder(box,p,p+Vec3(0,0,.047),.121,0xffc3ada1,14)
        cylinder(box,Vec3(0,y,rack.z+.17),Vec3(0,y,rack.z+.327),.067,COPPER,12)
    var display=Vec3(-.33,1.00,.27)
    cylinder(body,display,display+Vec3(0,0,.102),.174,BRASS,18)
    cylinder(body,display+Vec3(0,0,.104),display+Vec3(0,0,.111),.145,CREAM,18)
    for k in range(7):
        var a=.33+Float32(k)*.415
        var tip=Vec3(.123*cos(a),.123*sin(a),0)
        rod(body,display+Vec3(0,0,.113)+tip*.76,display+Vec3(0,0,.113)+tip,.009,GRAPHITE)
    rod(needle,Vec3(0,0,0),Vec3(.109,0,0),.012,RED)
    cylinder(indicators,Vec3(0,0,0),Vec3(0,0,.023),.058,0xff9cefbd,12)
    for k in range(2):
        var x=.22-.46*Float32(k)
        rail(box,Vec3(x,.87,-1.55),Vec3(x,-1.45,-1.8),Vec3(x+.18,-1.4,-2.25),.047,COPPER)
        rail(box,Vec3(x+.18,-1.4,-2.25),Vec3(x+.80,-1.78,-3.93),Vec3(x+.87,-1.32,-5.77),.047,COPPER)
    var plates=MeshBuilder(double_sided=True)
    decal(plates,Vec3(.035,.74,.439),Vec3(.274,0,0),Vec3(0,.085,0),.002,.504,.998,.996)
    var labels=mat_pbr(Vec3(.99,.95,.89),roughness=.50,metallic=.20,albedo_tex=stage.load_texture("examples/sketches/fern_exchange/garden-service-plates.jpg"))
    _=stage.add(plates^.finish(),labels,pos=pos,cast_shadows=False,name="Tester service plate")
    _=stage.add(body^.finish(),service_enamel(stage,Vec3(.96,.95,.91)),pos=pos,name="Violet Junction contact tester")
    _=stage.add(box^.finish(),mat_pbr(Vec3(.94,.90,.93),roughness=.36,metallic=.45),pos=pos,name="Induction test bus")
    var lift=pos+Vec3(0,1.03,-.34)
    _=stage.add(carriage^.finish(),mat_pbr(Vec3(.95,.95,.94),roughness=.39,metallic=.42),pos=lift,name="Tester indexing carriage")
    _=stage.add(ram^.finish(),mat_pbr(Vec3(.99,.92,.86),roughness=.28,metallic=.63),pos=lift+Vec3(0,0,-.317),name="Tester contact probe")
    _=stage.add(needle^.finish(),mat_pbr(Vec3(.99,.80,.72),roughness=.32),pos=pos+display+Vec3(0,0,.122),rot_deg=Vec3(0,0,150),name="Tester galvanometer needle")
    _=stage.add(indicators^.finish(),mat_emissive(Vec3(.50,1,.65),1.85),pos=pos+Vec3(-.26,1.03,-1.406),cast_shadows=False,name="Tester contact pilot")
