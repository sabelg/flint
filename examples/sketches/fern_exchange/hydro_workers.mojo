"""Two waterworks robots, a rail sampler and a portable bypass-valve driver."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from workshop_finish import chassis_contact, service_enamel
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from craft import PI, BRASS, block, rod
from machines import casing, cylinder, oval, rail, CREAM, RUBBER, GRAPHITE, STEEL, PETROL, COPPER
from hydro_job_layout import SAMPLE_X,WATER_Z,SOCKET_Z,RAIL_Y,BOTTLE_Y,VALVE_X,VALVE_Y,VALVE_Z,DRIVER_Z,DIAL_X,DIAL_Y,DIAL_Z

comptime SEA=UInt32(0xff53817a)
comptime OCHRE=UInt32(0xffd2a051)
comptime CRIMSON=UInt32(0xffa74d3e)
comptime BONE=UInt32(0xffddd6be)

def carriage(mut body: MeshBuilder,mut hardware: MeshBuilder,x:Float32,z:Float32,color:UInt32,span:Float32):
    # The tyres, machined hubs and lower torque links all share one axle line.
    casing(body,x,.43,z,.87,.27,span+.48,.125,.037,GRAPHITE)
    casing(body,x,.59,z,.92,.14,span+.43,.113,.024,color)
    for i in range(2):
        var side=Float32(2*i-1)
        var a=Vec3(x+side*.38,.225,z-span*.5)
        for j in range(2):
            var hub=a+Vec3(0,0,Float32(j)*span)
            var axis=Vec3(side,0,0)
            cylinder(hardware,hub,hub+axis*.17,.217,RUBBER,18)
            cylinder(hardware,hub+axis*.174,hub+axis*.195,.147,STEEL,16)
            cylinder(hardware,hub+axis*.196,hub+axis*.210,.103,PETROL,12)
            cylinder(hardware,hub+axis*.212,hub+axis*.231,.052,BRASS,6)
            for k in range(5):
                var angle=Float32(k)*PI*.4
                var lug=hub+axis*.20+Vec3(0,.116*cos(angle),.116*sin(angle))
                cylinder(hardware,lug,lug+axis*.012,.018,GRAPHITE,6)
            casing(body,hub.x+side*.070,.49,hub.z,.235,.084,.49,.048,.012,color)
            rod(hardware,hub+Vec3(-side*.014,.010,0),Vec3(x+side*.30,.48,z),.059,GRAPHITE)
        var y=Float32(.55)
        rod(hardware,Vec3(x+side*.49,y,z-span*.32),Vec3(x+side*.49,y,z+span*.32),.029,BRASS)
    for k in range(2):
        var zz=z+Float32(2*k-1)*(span*.5+.27)
        block(hardware,x,.44,zz,.81,.085,.077,RUBBER)
        for j in range(3):
            block(body,x-.23+.23*Float32(j),.445,zz,.081,.09,.088,CREAM)

def optical_head(mut housing:MeshBuilder,mut optic:MeshBuilder,size:Float32,shade:UInt32,wet_lab:Bool):
    # Build around the neck pivot. Both optical barrels sit inside a sealed
    # dark faceplate, under a projecting brow as on the service units in the film.
    var y=Float32(.115)
    casing(housing,0,y*size,0,.595*size,.35*size,.386*size,.080*size,.034*size,shade)
    casing(housing,0,y*size,.191*size,.525*size,.260*size,.042*size,.041*size,.016*size,RUBBER)
    casing(housing,0,.284*size,.044*size,.603*size,.065*size,.459*size,.067*size,.014*size,BONE)
    cylinder(housing,Vec3(0,-.178*size,0),Vec3(0,-.050*size,0),.099*size,GRAPHITE,12)
    for i in range(2):
        var side=Float32(2*i-1)
        var x=side*.125*size
        var r=Float32(.109 if i==0 else (.075 if wet_lab else .083))*size
        var axis=Vec3(0,0,1)
        var center=Vec3(x,(y+.010)*size,.211*size)
        cylinder(housing,center,center+axis*(.040*size),r,STEEL if i==0 else BRASS,16)
        cylinder(housing,center+axis*(.040*size),center+axis*(.058*size),r*.86,GRAPHITE,16)
        var glass=center+axis*(.062*size)
        cylinder(optic,glass,glass+axis*(.010*size),r*.77,UInt32(0xff486a70 if i==0 or wet_lab else 0xff80633b),18)
        cylinder(optic,glass+axis*(.011*size),glass+axis*(.014*size),r*.42,0xff142b30,12)
        block(optic,glass.x-.26*r,glass.y+.30*r,glass.z+.017*size,.33*r,.105*r,.005*size,0xffd0e3dc)
        cylinder(housing,Vec3(side*.296*size,.078*size,0),Vec3(side*.321*size,.078*size,0),.065*size,GRAPHITE,10)
    # Oblique side windows keep the ranging pair useful while the main
    # camera is pointing down the gantry or at a valve.
    for i in range(2):
        var side=Float32(i*2-1)
        var base=Vec3(side*.277,.150,-.069)*size
        var outward=Vec3(side*.98,0,-.205)*size
        cylinder(housing,base,base+outward*.048,.071*size,STEEL,14)
        cylinder(housing,base+outward*.048,base+outward*.058,.060*size,GRAPHITE,14)
        cylinder(optic,base+outward*.058,base+outward*.064,.044*size,0xff6caaa5,14)
        cylinder(optic,base+outward*.064,base+outward*.066,.021*size,0xff253c39,12)
    # Rear cover with a recessed heat-exchanger and two cam catches.
    block(housing,0,.123*size,-.195*size,.327*size,.115*size,.016*size,GRAPHITE)
    for i in range(3):
        block(housing,0,(.086+.035*Float32(i))*size,-.207*size,.277*size,.009*size,.011*size,STEEL)
    for i in range(2):
        var side=Float32(i*2-1)
        block(housing,side*.225*size,.146*size,-.195*size,.034*size,.084*size,.022*size,BRASS)
    for j in range(3):
        var xx=(-.085+.085*Float32(j))*size
        block(housing,xx,-.012*size,.215*size,.051*size,.019*size,.014*size,BRASS)
    if not wet_lab:
        # The driver's pressure-reading hood carries its own guarded work light.
        block(housing,.198*size,.228*size,.217*size,.089*size,.034*size,.016*size,0xffe5c384)
        rod(housing,Vec3(.248*size,.273*size,-.136*size),Vec3(.261*size,.435*size,-.169*size),.012*size,GRAPHITE)

def leg_jack(mut shell:MeshBuilder,mut steel:MeshBuilder,hip:Vec3,foot:Vec3,c:UInt32):
    var knee=Vec3(foot.x,.325,foot.z)
    cylinder(shell,hip,knee,.067,c,8)
    cylinder(steel,knee,foot+Vec3(0,.075,0),.035,STEEL,10)
    cylinder(steel,knee-Vec3(.081,0,0),knee+Vec3(.081,0,0),.071,GRAPHITE,12)
    cylinder(steel,foot+Vec3(0,.024,0),foot+Vec3(0,.070,0),.102,GRAPHITE,10)
    cylinder(steel,foot+Vec3(0,.006,0),foot+Vec3(0,.029,0),.105,RUBBER,10)

def seal_door(mut shell:MeshBuilder,mut steel:MeshBuilder,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32):
    casing(steel,x,y,z,w,h,.068,.029,.009,RUBBER)
    casing(shell,x,y,z+.020,w-.031,h-.025,.060,.028,.008,BONE)
    for i in range(2):
        var sx=Float32(i*2-1)
        block(steel,x+sx*(w*.5-.050),y+.010,z+.055,.035,.068,.014,GRAPHITE)
    block(steel,x,y-.006,z+.055,w*.25,.026,.016,STEEL)

def skin_ring(mut m:MeshBuilder,center:Vec3,radius:Float32,r:Float32,ink:UInt32,sides:Int):
    var prev=center+Vec3(radius,0,0)
    for j in range(1,sides+1):
        var a=Float32(j)*2*PI/Float32(sides)
        var next=center+Vec3(radius*cos(a),0,radius*sin(a))
        m.add_cylinder(prev,next,r,r,segments=5,color=ink,caps=False)
        prev=next

def service_plates(mut stage:Stage3D,cz:Float32,slot:Int,centre:Vec3,front:Vec3):
    var labels=MeshBuilder(double_sided=True)
    for side in range(2):
        var p=centre if side==0 else front
        var along=Vec3(0,0,-.342) if side==0 else Vec3(-.285,0,0)
        var up=Vec3(0,.076,0)
        var n=along.cross(up).normalized()
        var top=.5*Float32(slot)+.006
        var bottom=.5*Float32(slot+1)-.006
        var first=labels.add_vertex(p-along-up,n,.004,bottom)
        _=labels.add_vertex(p+along-up,n,.996,bottom)
        _=labels.add_vertex(p+along+up,n,.996,top)
        _=labels.add_vertex(p-along+up,n,.004,top)
        labels.add_quad(first,first+1,first+2,first+3)
    var printMat=mat_pbr(Vec3(.97,.96,.90),roughness=.41,metallic=.14,albedo_tex=stage.load_texture("examples/sketches/fern_exchange/hydro-robot-plates.jpg"))
    _=stage.add(labels^.finish(),printMat,pos=Vec3(0,0,cz),cast_shadows=False,name="Hydraulic robot service plates")

def sampling_robot(mut stage:Stage3D,cz:Float32) raises:
    var shell=MeshBuilder()
    var steel=MeshBuilder()
    var indicator=MeshBuilder()
    var structure=Vec3(0,0,cz)
    var x=SAMPLE_X
    var z=SOCKET_Z
    service_plates(stage,cz,0,Vec3(x-.424,.766,z+.062),Vec3(x,.590,z+.595))
    chassis_contact(stage,Vec3(x,0,cz+z),.46,.375)
    carriage(shell,steel,x,z,SEA,.75)
    casing(shell,x,.755,z+.03,.84,.32,1.06,.119,.037,SEA)
    # Sectioned laboratory enclosure, floor jacks and front-access tray.
    for side_idx in range(2):
        var side=Float32(2*side_idx-1)
        leg_jack(shell,steel,Vec3(x+side*.35,.53,z+.20),Vec3(x+side*.64,0,z+.34),SEA)
        rod(steel,Vec3(x+side*.34,.42,z-.32),Vec3(x+side*.47,.29,z-.10),.039,STEEL)
    seal_door(shell,steel,x,.988,z+.477,.56,.17)
    casing(shell,x,.934,z+.04,.77,.075,1.02,.095,.019,BONE)
    # The open assay collar registers the descending bottle. Twin rear
    # uprights and diagonal stays carry the cantilever over the clarifier.
    cylinder(steel,Vec3(x,.955,z),Vec3(x,1.05,z),.239,GRAPHITE)
    cylinder(steel,Vec3(x,1.05,z),Vec3(x,1.12,z),.215,BRASS)
    cylinder(steel,Vec3(x,1.12,z),Vec3(x,1.13,z),.164,RUBBER)
    for j in range(2):
        var side=Float32(2*j-1)
        var mast=Vec3(x+side*.315,.96,z+.34)
        block(shell,mast.x,2.05,mast.z,.121,2.18,.145,SEA)
        rod(steel,mast+Vec3(0,0,-.095),mast+Vec3(0,2.12,-.095),.032,STEEL)
        rod(steel,mast+Vec3(0,.38,0),Vec3(mast.x,2.93,z-.36),.060,GRAPHITE)
        var b=Vec3(x+side*.215,RAIL_Y,z+.47)
        var e=Vec3(b.x,RAIL_Y,WATER_Z-.23)
        rod(shell,b,e,.060,BONE)
        rod(steel,b+Vec3(0,-.107,0),e+Vec3(0,-.107,0),.036,STEEL)
        rod(steel,mast+Vec3(0,1.99,0),Vec3(b.x,RAIL_Y-.12,z+.43),.074,GRAPHITE)
        rod(steel,mast+Vec3(0,1.73,0),Vec3(b.x,RAIL_Y-.12,WATER_Z+.18),.047,BRASS)
        for k in range(4):
            var zz=z-.34+.151*Float32(k)
            block(steel,x+side*.42,.772,zz,.017,.109,.059,RUBBER)
        cylinder(steel,Vec3(mast.x,1.16,mast.z),Vec3(mast.x,1.25,mast.z),.111,BRASS)
    # The dock funnels a swaying cartridge between two stainless guide forks.
    for i in range(2):
        var s=Float32(2*i-1)
        var jaw=Vec3(x+s*.201,1.12,z)
        rod(steel,jaw,jaw+Vec3(s*.045,.273,0),.023,STEEL)
        rod(steel,jaw+Vec3(s*.045,.273,0),jaw+Vec3(s*.086,.327,0),.026,BRASS)
    # Lower the head onto a reinforced cantilever and exposed neck bellows.
    rod(shell,Vec3(x-.30,1.21,z-.32),Vec3(x-.48,1.47,z-.21),.071,SEA)
    for i in range(4):
        var h=1.455+Float32(i)*.029
        cylinder(steel,Vec3(x-.48,h,z-.21),Vec3(x-.48,h+.019,z-.21),.094,GRAPHITE,12)
    for k in range(4):
        var zz=WATER_Z-.20+.67*Float32(k)
        rod(steel,Vec3(x-.218,RAIL_Y+.042,zz),Vec3(x+.218,RAIL_Y+.042,zz),.029,GRAPHITE)
    rail(steel,Vec3(x-.38,1.05,z+.36),Vec3(x-.49,1.14,z+.74),Vec3(x-.24,.66,z+.59),.036,RUBBER)
    cylinder(steel,Vec3(x-.30,.93,z-.32),Vec3(x-.30,1.35,z-.32),.065,GRAPHITE)
    for k in range(4):
        var ww=x+.33
        var zz=z-.34+Float32(k)*.17
        cylinder(steel,Vec3(ww,.96,zz),Vec3(ww,1.163,zz),.055,0xff708f87)
        cylinder(steel,Vec3(ww,1.163,zz),Vec3(ww,1.206,zz),.059,CREAM)
    casing(shell,x,.760,z+.566,.58,.215,.041,.039,.011,GRAPHITE)
    block(indicator,x,.762,z+.596,.35,.093,.020,0xff9bdac2)
    var bodyMat=service_enamel(stage,Vec3(.96,.96,.90))
    var machineMat=mat_pbr(Vec3(.91,.94,.89),roughness=.40,metallic=.56)
    _=stage.add(shell^.finish(),bodyMat,pos=structure,name="Clarifier sampling robot")
    _=stage.add(steel^.finish(),machineMat,pos=structure,name="Sampler suspension and mast")
    _=stage.add(indicator^.finish(),mat_emissive(Vec3(.25,.66,.37),1.22),pos=structure,name="Sampler assay window")
    var head=MeshBuilder()
    var optic=MeshBuilder()
    optical_head(head,optic,1.13,CREAM,True)
    var head_origin=Vec3(x-.48,1.66,cz+z-.21)
    _=stage.add(head^.finish(),bodyMat,pos=head_origin,name="Sampler survey lens")
    _=stage.add(optic^.finish(),mat_pbr(Vec3(.92,1,1),roughness=.13,metallic=.24,clearcoat=.78),pos=head_origin,name="Sampler stereo glass")
    var crosshead=MeshBuilder()
    casing(crosshead,0,.075,0,.57,.182,.42,.057,.015,SEA)
    for i in range(2):
        var sx=Float32(i*2-1)
        cylinder(crosshead,Vec3(sx*.173,.072,.025),Vec3(sx*.326,.072,.025),.118,RUBBER,14)
        cylinder(crosshead,Vec3(sx*.325,.072,.025),Vec3(sx*.338,.072,.025),.076,BRASS,12)
    # Guard yoke and rollers carry a wound, rotating drum above the hoist.
    for i in range(2):
        var s=Float32(2*i-1)
        block(crosshead,s*.166,-.024,-.08,.038,.273,.176,STEEL)
    casing(crosshead,0,.18,-.045,.41,.068,.34,.042,.012,BONE)
    block(crosshead,0,-.025,0,.24,.125,.19,GRAPHITE)
    _=stage.add(crosshead^.finish(),bodyMat,pos=Vec3(x,RAIL_Y,cz+WATER_Z),name="Sampler bridge carriage")
    var drum=MeshBuilder()
    cylinder(drum,Vec3(-.165,0,0),Vec3(.165,0,0),.092,GRAPHITE,14)
    for i in range(7):
        var sx=Float32(i)*.042-.138
        cylinder(drum,Vec3(sx,0,0),Vec3(sx+.023,0,0),.098,STEEL,12)
    for i in range(2):
        var s=Float32(2*i-1)
        cylinder(drum,Vec3(s*.16,0,0),Vec3(s*.187,0,0),.122,BRASS,14)
    block(drum,-.191,.059,0,.012,.085,.025,BONE)
    _=stage.add(drum^.finish(),machineMat,pos=Vec3(x,RAIL_Y-.09,cz+WATER_Z-.097),name="Sampler winding drum")
    var cable=MeshBuilder()
    rod(cable,Vec3(0,0,0),Vec3(0,1,0),.024,GRAPHITE)
    _=stage.add(cable^.finish(),machineMat,pos=Vec3(x,BOTTLE_Y+.31,cz+WATER_Z),scale=Vec3(1,RAIL_Y-(BOTTLE_Y+.31),1),name="Sampler hoist line")
    var bottle=MeshBuilder()
    # An open sight cage leaves the sample and its level visible in motion.
    for i in range(5):
        var h=Float32(i)*.058-.127
        block(bottle,-.102,h,.052,.050,.012,.014,BONE)
    for i in range(2):
        var h=Float32(-.166)+.362*Float32(i)
        cylinder(bottle,Vec3(0,h-.039,0),Vec3(0,h+.022,0),.137,BRASS,16)
    for i in range(4):
        var a=Float32(i)*PI*.50
        var r=Vec3(.119*cos(a),0,.119*sin(a))
        rod(bottle,r+Vec3(0,-.152,0),r+Vec3(0,.202,0),.015,STEEL)
    bottle.add_cylinder(Vec3(0,.222,0),Vec3(0,.311,0),.13,.035,segments=16,color=GRAPHITE)
    bottle.add_cylinder(Vec3(0,-.25,0),Vec3(0,-.182,0),.048,.118,segments=16,color=GRAPHITE)
    _=stage.add(bottle^.finish(),mat_pbr(Vec3(.97,.98,.91),roughness=.27,metallic=.47,clearcoat=.39),pos=Vec3(x,BOTTLE_Y,cz+WATER_Z),name="Sampler dipping bottle")
    var glass=MeshBuilder()
    glass.add_cylinder(Vec3(0,-.155,0),Vec3(0,.190,0),.114,.114,segments=20,color=0xffc7e0da,caps=False)
    _=stage.add(glass^.finish(),mat_pbr(Vec3(.83,.97,.94),roughness=.10,metallic=.06,clearcoat=.70,opacity=.24),pos=Vec3(x,BOTTLE_Y,cz+WATER_Z),cast_shadows=False,name="Sampler glass sleeve")
    # Spring jaws hinge at the station. Their lined tips clamp the lower cage
    # only after the bottle is fully located on the assay plunger.
    for i in range(2):
        var jaw=MeshBuilder()
        var side=Float32(i*2-1)
        var pivot=Vec3(x+side*.239,1.040,cz+z)
        cylinder(jaw,Vec3(0,0,-.053),Vec3(0,0,.053),.051,BRASS,10)
        rod(jaw,Vec3(0,0,0),Vec3(-side*.053,.124,0),.034,STEEL)
        rod(jaw,Vec3(-side*.053,.124,0),Vec3(-side*.086,.187,0),.028,STEEL)
        block(jaw,-side*.092,.185,0,.048,.062,.111,RUBBER)
        var nm="Sampler port clamp" if i==0 else "Sampler starboard clamp"
        _=stage.add(jaw^.finish(),machineMat,pos=pivot,name=nm)
    var flask=MeshBuilder()
    cylinder(flask,Vec3(0,0,0),Vec3(0,.345,0),.105,0xff81bfae,18)
    cylinder(flask,Vec3(0,.342,0),Vec3(0,.349,0),.102,0xffbadac6,18)
    _=stage.add(flask^.finish(),mat_pbr(Vec3(.84,.98,.95),roughness=.17,metallic=.18,clearcoat=.88),pos=Vec3(x,BOTTLE_Y-.139,cz+WATER_Z),name="Sampler liquid column")
    var drip=MeshBuilder()
    for j in range(3):
        var s=Float32(j)
        drip.add_ellipsoid(Vec3(.032*s,-.11*s,.02*s),Vec3(.018,.041-.007*s,.018),rings=4,segments=8,color=0xffc2e9d9)
    _=stage.add(drip^.finish(),mat_pbr(Vec3(.79,.97,1),roughness=.09,metallic=.31,clearcoat=.8),pos=Vec3(x,1.90,cz+WATER_Z),cast_shadows=False,name="Sampler drain droplets")
    var plunger=MeshBuilder()
    cylinder(plunger,Vec3(0,0,0),Vec3(0,.136,0),.029,STEEL,10)
    cylinder(plunger,Vec3(0,.123,0),Vec3(0,.155,0),.049,BRASS,10)
    _=stage.add(plunger^.finish(),machineMat,pos=Vec3(x,1.106,cz+z),name="Sampler assay plunger")
    var ripple=MeshBuilder()
    for j in range(22):
        var a=Float32(j)*2*PI/22
        var b=a+2*PI/22
        rod(ripple,Vec3(.48*cos(a),0,.48*sin(a)),Vec3(.48*cos(b),0,.48*sin(b)),.008,0xffb7ddd0)
    _=stage.add(ripple^.finish(),mat_pbr(Vec3(.89,.98,1),roughness=.14,metallic=.20),pos=Vec3(x,1.932,cz+WATER_Z),scale=Vec3(.14,1,.14),cast_shadows=False,name="Sampler surface ripple")

    var wake=MeshBuilder()
    skin_ring(wake,Vec3(0,0,0),.46,.009,0xffbdd7c8,24)
    _=stage.add(wake^.finish(),mat_pbr(Vec3(.82,.96,.97),roughness=.22,metallic=.22),pos=Vec3(x,1.932,cz+WATER_Z),cast_shadows=False,name="Sampler withdrawal wake")

def valve_robot(mut stage:Stage3D,cz:Float32) raises:
    var shell=MeshBuilder()
    var steel=MeshBuilder()
    var status=MeshBuilder()
    var p=Vec3(0,0,cz)
    var x=VALVE_X
    var y=VALVE_Y
    var z=VALVE_Z
    var robotZ=Float32(.64)
    service_plates(stage,cz,1,Vec3(x-.420,.747,robotZ+.07),Vec3(x,.735,robotZ+.642))
    chassis_contact(stage,Vec3(x,0,cz+robotZ),.46,.39)
    carriage(shell,steel,x,robotZ,OCHRE,.78)
    casing(shell,x,.738,robotZ+.07,.83,.23,1.13,.118,.032,OCHRE)
    # Port-side doubled reaction shoe bears on the bridge paving while the
    # smaller outboard steady stays inside the granite bullnose.
    leg_jack(shell,steel,Vec3(x-.27,.55,robotZ-.24),Vec3(x-.545,0,robotZ-.43),OCHRE)
    leg_jack(shell,steel,Vec3(x+.27,.55,robotZ-.24),Vec3(x+.390,0,robotZ-.43),OCHRE)
    seal_door(shell,steel,x,.937,robotZ+.532,.62,.183)
    casing(shell,x,.894,robotZ+.29,.79,.13,.68,.098,.022,BONE)
    for i in range(2):
        var s=Float32(2*i-1)
        var foot=Vec3(x+s*.311,.80,robotZ-.25)
        var shoulder=Vec3(x+s*.277,y,robotZ-.29)
        var heel=foot+Vec3(0,0,.41)
        # Twin hydraulic rams brace the tool to resist reaction torque.
        cylinder(steel,heel,heel+(shoulder-heel)*.58,.080,PETROL,14)
        rod(steel,heel+(shoulder-heel)*.52,shoulder,.044,STEEL)
        rod(shell,foot,shoulder,.096,OCHRE)
        cylinder(steel,shoulder-Vec3(s*.09,0,0),shoulder+Vec3(s*.065,0,0),.124,GRAPHITE,16)
        cylinder(steel,shoulder+Vec3(s*.067,0,0),shoulder+Vec3(s*.082,0,0),.058,BRASS,8)
        rail(steel,heel+Vec3(0,.07,0),heel+Vec3(s*.18,.62,.05),shoulder+Vec3(0,0,.06),.032,RUBBER)
    # Drive motor, radiator fins, protected camera pedestal and amber torque gauge.
    cylinder(steel,Vec3(x,y,.221),Vec3(x,y,.81),.205,PETROL,18)
    for i in range(6):
        var zz=.44+.056*Float32(i)
        cylinder(steel,Vec3(x,y,zz),Vec3(x,y,zz+.021),.218,GRAPHITE,16)
    cylinder(steel,Vec3(x,y,.142),Vec3(x,y,.36),.229,BRASS,16)
    cylinder(steel,Vec3(x,y,.113),Vec3(x,y,.148),.182,RUBBER,16)
    for k in range(7):
        var xx=x-.25+Float32(k)*.083
        block(steel,xx,.967,robotZ+.38,.043,.025,.34,GRAPHITE)
    cylinder(steel,Vec3(x-.29,.91,robotZ+.33),Vec3(x-.29,1.26,robotZ+.33),.066,GRAPHITE,12)
    # Cast elbow cradle for a raised observation head. Its cable has a service
    # loop around the trunnion so the head can follow the wheel and gauge.
    var sensor=Vec3(x-.428,1.62,robotZ+.19)
    cylinder(shell,Vec3(x-.28,1.10,robotZ+.32),sensor-Vec3(0,.16,0),.083,OCHRE,10)
    rail(steel,Vec3(x-.35,1.03,robotZ+.35),sensor+Vec3(-.21,-.26,0),sensor-Vec3(0,.11,0),.021,RUBBER)
    for k in range(3):
        var hh=1.42+.032*Float32(k)
        cylinder(steel,Vec3(sensor.x,hh,sensor.z),Vec3(sensor.x,hh+.018,sensor.z),.092,GRAPHITE,12)
    block(status,x+.33,.86,robotZ+.587,.089,.090,.013,0xffe6b66c)
    # Pipe and wheel live on the bridge, separate from the tender. A pressure
    # take-off turns down past the deck toward the collecting main.
    var hub=Vec3(x,y,z)
    var tail=hub-Vec3(0,0,.31)
    cylinder(steel,tail-Vec3(0,.52,0),tail+Vec3(0,.13,0),.177,PETROL,16)
    cylinder(steel,tail,hub+Vec3(0,0,.024),.105,BRASS,16)
    var low=Vec3(x,.74,z-.31)
    cylinder(steel,low,tail,.14,GRAPHITE,16)
    cylinder(steel,low,low+Vec3(.89,0,0),.17,PETROL,16)
    cylinder(steel,low+Vec3(.89,0,0),low+Vec3(.89,-1.59,0),.159,PETROL,16)
    for j in range(3):
        var a=low+Vec3(.13+.303*Float32(j),0,0)
        cylinder(steel,a,a+Vec3(.059,0,0),.213,BRASS,12)
    # Upper relief branch discharges beyond the bridge into the lower pool.
    var outlet=Vec3(x+1.52,.52,z-.31)
    cylinder(steel,low+Vec3(.88,0,0),Vec3(outlet.x,.74,outlet.z),.115,PETROL,14)
    cylinder(steel,Vec3(outlet.x,.795,outlet.z),outlet,.120,PETROL,14)
    cylinder(steel,outlet-Vec3(0,.018,0),outlet+Vec3(0,.043,0),.141,BRASS,16)
    cylinder(steel,tail+Vec3(0,.13,0),tail+Vec3(0,.25,0),.091,BRASS,12)
    for k in range(4):
        var h=.29+.076*Float32(k)
        block(steel,x+.119,y+h,z-.31,.050,.012,.056,BONE)
    rod(steel,tail+Vec3(.14,.23,0),tail+Vec3(.14,.57,0),.017,GRAPHITE)
    var gauge=Vec3(DIAL_X,DIAL_Y,DIAL_Z)
    var axis=Vec3(0,0,1)
    rod(steel,low+Vec3(.59,0,0),gauge-Vec3(0,.13,.07),.052,BRASS)
    cylinder(steel,gauge-axis*.16,gauge-axis*.029,.273,GRAPHITE,24)
    cylinder(steel,gauge-axis*.028,gauge-axis*.008,.242,BRASS,24)
    cylinder(shell,gauge-axis*.007,gauge,.215,BONE,24)
    for j in range(13):
        var a=Float32(j-6)*.190
        var r=Vec3(sin(a),cos(a),0)
        rod(steel,gauge+r*.164+axis*.005,gauge+r*.199+axis*.005,.008,CRIMSON if j>=10 else GRAPHITE)
    # A transverse reaction saddle receives the tender's second arm.
    var saddle=Vec3(x-.325,1.295,-.607)
    rod(steel,tail-Vec3(0,.38,0),saddle+Vec3(0,0,-.19),.051,PETROL)
    rod(steel,saddle+Vec3(0,0,-.19),saddle,.048,STEEL)
    block(steel,saddle.x,saddle.y,saddle.z,.154,.062,.162,BRASS)
    var industrial=service_enamel(stage,Vec3(.94,.94,.87))
    var exposed=mat_pbr(Vec3(.91,.94,.90),roughness=.38,metallic=.58)
    _=stage.add(shell^.finish(),industrial,pos=p,name="Spillway bypass robot")
    _=stage.add(steel^.finish(),exposed,pos=p,name="Bypass motor and pressure main")
    _=stage.add(status^.finish(),mat_emissive(Vec3(1,.57,.18),.85),pos=p,name="Bypass torque indicator")
    var eye=MeshBuilder()
    var optic=MeshBuilder()
    optical_head(eye,optic,1.08,OCHRE,False)
    _=stage.add(eye^.finish(),industrial,pos=p+sensor,name="Bypass inspection head")
    _=stage.add(optic^.finish(),mat_pbr(Vec3(.95,.99,1),roughness=.12,metallic=.26,clearcoat=.82),pos=p+sensor,name="Bypass sight glass")
    var wheel=MeshBuilder()
    for j in range(24):
        var a=Float32(j)*PI/12
        var b=a+PI/12
        var r=Vec3(.474*cos(a),.474*sin(a),0)
        var s=Vec3(.474*cos(b),.474*sin(b),0)
        rod(wheel,r,s,.048,CRIMSON)
        if j%6==0: rod(wheel,Vec3(0,0,.054),r,.032,CRIMSON)
    cylinder(wheel,Vec3(0,0,-.032),Vec3(0,0,.098),.096,BRASS,6)
    cylinder(wheel,Vec3(0,0,.098),Vec3(0,0,.141),.073,STEEL,6)
    cylinder(wheel,Vec3(0,.472,0),Vec3(0,.472,.16),.048,GRAPHITE,12)
    cylinder(wheel,Vec3(0,.472,.155),Vec3(0,.472,.186),.047,BONE,12)
    _=stage.add(wheel^.finish(),industrial,pos=p+hub,name="Bypass handwheel")
    var spindle=MeshBuilder()
    cylinder(spindle,Vec3(0,0,0),Vec3(0,.247,0),.046,STEEL,10)
    for j in range(6):
        var h=.013+.035*Float32(j)
        cylinder(spindle,Vec3(0,h,0),Vec3(0,h+.015,0),.056,BRASS,10)
    cylinder(spindle,Vec3(0,.245,0),Vec3(0,.284,0),.070,CRIMSON,10)
    _=stage.add(spindle^.finish(),exposed,pos=tail+p+Vec3(0,.165,0),name="Bypass rising valve stem")
    var fan=MeshBuilder()
    cylinder(fan,Vec3(0,0,0),Vec3(0,0,.046),.062,BRASS,12)
    for j in range(6):
        var a=Float32(j)*PI/3
        var b=a+.36
        var root=Vec3(.054*cos(a),.054*sin(a),.019)
        var tip=Vec3(.146*cos(b),.146*sin(b),.041)
        cylinder(fan,root,tip,.023,STEEL,6)
    _=stage.add(fan^.finish(),exposed,pos=Vec3(x,y,cz+.82),name="Bypass motor impeller")
    var spring=MeshBuilder()
    # Tangential reaction arm on the gear case deflects against its rubber stop.
    var knee=Vec3(-.20,-.093,0)
    rod(spring,Vec3(0,0,0),knee,.044,BRASS)
    rod(spring,knee,Vec3(-.268,-.40,.033),.034,STEEL)
    cylinder(spring,knee-Vec3(0,0,.04),knee+Vec3(0,0,.043),.073,GRAPHITE,12)
    _=stage.add(spring^.finish(),exposed,pos=Vec3(x,y,cz+.27),name="Bypass reaction linkage")
    # Each link is authored along -Z. The near arm seats two pads against
    # the plant's fixed saddle before the powered socket starts turning.
    var upper=MeshBuilder()
    rod(upper,Vec3(0,0,0),Vec3(0,0,-.530),.055,OCHRE)
    rod(upper,Vec3(-.050,-.025,-.04),Vec3(-.050,-.025,-.466),.024,STEEL)
    cylinder(upper,Vec3(-.070,0,0),Vec3(.070,0,0),.086,GRAPHITE,12)
    var fore=MeshBuilder()
    rod(fore,Vec3(0,0,0),Vec3(0,0,-.580),.043,STEEL)
    cylinder(fore,Vec3(0,0,-.040),Vec3(0,0,-.279),.062,GRAPHITE,12)
    cylinder(fore,Vec3(-.080,0,0),Vec3(.080,0,0),.077,BRASS,12)
    rail(fore,Vec3(.028,0,-.028),Vec3(.061,.089,-.214),Vec3(.029,0,-.337),.015,RUBBER)
    var socket=Vec3(x-.325,1.33,cz+.42)
    _=stage.add(upper^.finish(),industrial,pos=socket,name="Bypass reaction shoulder")
    _=stage.add(fore^.finish(),exposed,pos=socket,name="Bypass reaction forearm")
    for j in range(2):
        var pad=MeshBuilder()
        var side=Float32(j*2-1)
        var elbow=Vec3(0,side*.073,-.076)
        rod(pad,Vec3(0,0,0),elbow,.025,STEEL)
        rod(pad,elbow,Vec3(0,side*.055,-.186),.024,STEEL)
        block(pad,0,side*.054,-.186,.118,.046,.070,RUBBER)
        var nm="Bypass lower grip" if j==0 else "Bypass upper grip"
        _=stage.add(pad^.finish(),exposed,pos=socket,name=nm)
    var quill=MeshBuilder()
    cylinder(quill,Vec3(0,0,0),Vec3(0,0,1),.079,STEEL,16)
    for j in range(4):
        var a=Float32(j)*PI*.5
        var r=Vec3(.078*cos(a),.078*sin(a),0)
        rod(quill,r,r+Vec3(0,0,.997),.013,BRASS)
    _=stage.add(quill^.finish(),exposed,pos=Vec3(x,y,cz+DRIVER_Z+.10),scale=Vec3(1,1,.30-DRIVER_Z-.10),name="Bypass telescopic quill")
    var tool=MeshBuilder()
    # A recessed pocket between the three hard jaws clears the hex on
    # approach. Only the flats contact it when the sliding collet locks.
    cylinder(tool,Vec3(0,0,.046),Vec3(0,0,.142),.139,GRAPHITE,12)
    cylinder(tool,Vec3(0,0,.137),Vec3(0,0,.246),.104,BRASS,12)
    for j in range(3):
        var a=Float32(j)*2*PI/3
        var r=Vec3(.100*cos(a),.100*sin(a),0)
        cylinder(tool,r-Vec3(0,0,.059),r+Vec3(0,0,.069),.043,STEEL,6)
        cylinder(tool,r+Vec3(0,0,.067),r+Vec3(0,0,.101),.045,BRASS,6)
    _=stage.add(tool^.finish(),exposed,pos=Vec3(x,y,cz+DRIVER_Z),name="Bypass drive socket")
    var collar=MeshBuilder()
    cylinder(collar,Vec3(0,0,0),Vec3(0,0,.064),.145,BRASS,14)
    cylinder(collar,Vec3(0,0,.021),Vec3(0,0,.040),.148,RUBBER,14)
    block(collar,0,.143,.047,.044,.010,.026,BONE)
    _=stage.add(collar^.finish(),exposed,pos=Vec3(x,y,cz+DRIVER_Z+.14),name="Bypass locking collar")
    var jet=MeshBuilder()
    jet.add_cylinder(Vec3(0,0,0),Vec3(0,-2.147,0),.096,.063,segments=12,color=0xff90bdba)
    for i in range(3):
        var a=Float32(i)*2*PI/3
        var r=Vec3(cos(a),0,sin(a))
        jet.add_cylinder(r*.075,r*.045-Vec3(0,2.148,0),.023,.016,segments=5,color=0xffb2d3cb)
    var water=mat_pbr(Vec3(.90,.99,1),roughness=.13,metallic=.15,clearcoat=.67)
    _=stage.add(jet^.finish(),water,pos=p+outlet,cast_shadows=False,name="Bypass discharge stream")
    var foam=MeshBuilder()
    skin_ring(foam,Vec3(0,0,0),.25,.018,0xffafcfca,24)
    skin_ring(foam,Vec3(.032,0,-.039),.38,.012,0xff93b9b4,28)
    for j in range(7):
        var a=Float32(j)*2*PI/7
        var r=Vec3(.13*cos(a),0,.13*sin(a))
        foam.add_cylinder(r,r*1.54+Vec3(0,.104+.052*sin(a*3),0),.031,.009,segments=5,color=0xffc3dcd0)
    _=stage.add(foam^.finish(),water,pos=Vec3(outlet.x,-1.625,cz+outlet.z),cast_shadows=False,name="Bypass discharge splash")
    var needle=MeshBuilder()
    rod(needle,Vec3(0,-.043,.012),Vec3(0,.180,.012),.012,CRIMSON)
    cylinder(needle,Vec3(0,0,.010),Vec3(0,0,.028),.032,GRAPHITE,12)
    _=stage.add(needle^.finish(),industrial,pos=p+gauge,name="Bypass pressure needle")
