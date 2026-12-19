"""Longitudinal 2KD diesel and the thermal, fuel and electrical paths around it."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Quat, Vec2, Vec3
from flint.procedural.shapes import box, cylinder, extrude, lathe, torus, tube
from bay_finishes import Finishes
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D

comptime SHAFT_Y: Float32 = 0.765
comptime SHAFT_Z: Float32 = 1.265
comptime THROW: Float32 = 0.0469
comptime ROD: Float32 = 0.151
comptime TURN: Float32 = 6.283185307


def part(mut stage: Stage3D, group: Int, name: String, mesh: NativeMesh, material: StageMaterial,
         pos: Vec3, rot: Vec3 = Vec3(), scale: Vec3 = Vec3(1,1,1)):
    _ = stage.add(mesh,material,pos=pos,rot_deg=rot,scale=scale,parent=group,name=name)


def pipe(mut stage: Stage3D, group: Int, name: String, var points: List[Vec3], radius: Float32, material: StageMaterial):
    # Keep authored transforms near the component for focus and exploded views.
    var center = Vec3()
    for p in points:
        center = center + p
    center = center*(Float32(1)/Float32(len(points)))
    for i in range(len(points)):
        points[i] = points[i]-center
    part(stage,group,name,tube(points,radius=radius,segs=24,sides=10),material,center)


def ribbed_core(width: Float32, height: Float32, rows: Int) -> NativeMesh:
    var m = MeshBuilder()
    m.add_beveled_box(Vec3(),Vec3(width*.50,height*.50,.016),.006)
    for i in range(rows):
        var y = (Float32(i)+.5)*height/Float32(rows)-height*.5
        m.add_beveled_box(Vec3(0,y,.018),Vec3(width*.491,.004,.010),.002)
        m.add_beveled_box(Vec3(0,y,-.018),Vec3(width*.491,.004,.010),.002)
    for j in range(5):
        var x = (Float32(j)-2)*width*.19
        m.add_beveled_box(Vec3(x,0,.027),Vec3(.003,height*.49,.003),.002)
    return m^.finish()


def crank() -> NativeMesh:
    var m = MeshBuilder()
    for i in range(4):
        var z = .165-.11*Float32(i)
        var y = THROW if i == 0 or i == 3 else -THROW
        m.add_cylinder(Vec3(0,y,z-.025),Vec3(0,y,z+.025),.022,.022,20)
        for j in range(2):
            var plane = z+Float32(j*2-1)*.034
            m.add_ellipsoid(Vec3(0,-.28*y,plane),Vec3(.052,.076,.013),10,20)
    for i in range(5):
        var z = .220-.110*Float32(i)
        m.add_cylinder(Vec3(0,0,z-.014),Vec3(0,0,z+.014),.025,.025,24)
    m.add_cylinder(Vec3(0,0,.22),Vec3(0,0,.319),.021,.018,16)
    return m^.finish()


def cam(lobe_phase: Float32) -> NativeMesh:
    var m = MeshBuilder()
    m.add_cylinder(Vec3(0,0,-.235),Vec3(0,0,.253),.013,.013,20)
    for i in range(4):
        var phase = lobe_phase + Float32(i)*TURN*.25
        var z = .165-.11*Float32(i)
        for j in range(2):
            var at = z+Float32(2*j-1)*.021
            m.add_ellipsoid(Vec3(.009*cos(phase),.009*sin(phase),at),Vec3(.024,.026,.009),8,16)
    return m^.finish()


def add_head_cover(mut stage: Stage3D, castings: Int, m: Finishes):
    var cover = MeshBuilder()
    var bolts = MeshBuilder()
    cover.add_beveled_box(Vec3(0,-.014,0),Vec3(.135,.019,.269),.011)
    for side in range(2):
        var sx = Float32(side*2-1)
        cover.add_beveled_box(Vec3(sx*.068,.004,0),Vec3(.053,.025,.261),.018)
        for i in range(3):
            var x = sx*(.045+Float32(i)*.019)
            # Leave a flat pad at the front for the filler neck.
            var end = Float32(.090) if side == 1 else Float32(.229)
            cover.add_beveled_box(Vec3(x,.029,(end-.229)*.5),Vec3(.003,.004,(end+.229)*.5),.002)
        for j in range(4):
            var z = .236-Float32(j)*.157
            var x = sx*.128
            cover.add_cylinder(Vec3(x,-.027,z),Vec3(x,.002,z),.012,.012,12)
            bolts.add_cylinder(Vec3(x,.002,z),Vec3(x,.009,z),.008,.008,6)
    var origin = Vec3(0,1.144,SHAFT_Z)
    part(stage,castings,"Cylinder head cover",cover^.finish(),m.alloy,origin)
    part(stage,castings,"Cylinder head cover bolts",bolts^.finish(),m.bright,origin)
    var gasket: List[Vec3] = [Vec3(-.116,0,-.262),Vec3(.116,0,-.262),Vec3(.130,0,-.245),
        Vec3(.130,0,-.080),Vec3(.130,0,.080),Vec3(.130,0,.245),Vec3(.116,0,.262),
        Vec3(-.116,0,.262),Vec3(-.130,0,.245),Vec3(-.130,0,.080),Vec3(-.130,0,-.080),Vec3(-.130,0,-.245)]
    part(stage,castings,"Cylinder head cover gasket",tube(gasket,.0045,64,6,closed=True),
         m.rubber,Vec3(0,1.110,SHAFT_Z))
    var neck: List[Vec2] = [Vec2(.020,-.009),Vec2(.028,-.009),Vec2(.026,.010),Vec2(.020,.010),Vec2(.020,-.009)]
    part(stage,castings,"Oil filler neck",lathe(neck,24),m.alloy,Vec3(.062,1.176,1.410))
    var cap = MeshBuilder()
    cap.add_cylinder(Vec3(0,-.009,0),Vec3(0,.008,0),.031,.033,24)
    cap.add_beveled_box(Vec3(0,.012,0),Vec3(.026,.006,.006),.004)
    for i in range(8):
        var a = Float32(i)*TURN/8
        cap.add_cylinder(Vec3(.030*cos(a),-.006,.030*sin(a)),Vec3(.030*cos(a),.006,.030*sin(a)),.005,.005,8)
    part(stage,castings,"Oil filler cap",cap^.finish(),m.polymer,Vec3(.062,1.190,1.410))


def add_timing_drive(mut stage: Stage3D, castings: Int, valves: Int, m: Finishes):
    # The gear train drives the supply pump shaft. A separate short belt
    # connects that shaft to the intake camshaft on the 2KD.
    var pump = Vec3(-.130,.942,1.537)
    var camshaft = Vec3(-.034,1.093,1.537)
    var center = (pump+camshaft)*.5
    var along = (camshaft-pump).normalized()
    var across = Vec3(along.y,-along.x,0)
    var radius = Float32(.055)
    var sprocket = MeshBuilder()
    sprocket.add_cylinder(Vec3(0,0,-.011),Vec3(0,0,.011),.052,.052,32)
    sprocket.add_cylinder(Vec3(0,0,.011),Vec3(0,0,.018),.020,.020,16)
    sprocket.add_cylinder(Vec3(0,0,.018),Vec3(0,0,.023),.012,.012,6)
    for i in range(32):
        var a = Float32(i)*TURN/32
        sprocket.add_cylinder(Vec3(.052*cos(a),.052*sin(a),-.011),Vec3(.052*cos(a),.052*sin(a),.011),.0025,.0025,6)
    var pulley = sprocket^.finish()
    part(stage,valves,"Intake camshaft timing pulley",pulley,m.iron,camshaft)
    part(stage,valves,"Supply pump drive shaft pulley",pulley,m.iron,pump)
    var path = List[Vec3]()
    for end in range(2):
        var sign = Float32(1-end*2)
        var at = (camshaft if end == 0 else pump)-center
        for i in range(13):
            var a = Float32(i)*TURN/24
            path.append(at + (across*cos(a)+along*sin(a))*(radius*sign))
        path.append(across*(-sign*radius))
    part(stage,valves,"Timing belt",tube(path,.0025,80,8,closed=True),m.rubber,center,scale=Vec3(1,1,4.6))
    var idler = center+across*(radius+.024)
    part(stage,valves,"Timing belt idler",cylinder(.0215,.0215,.024,segs=24),m.bright,idler,Vec3(90,0,0))
    var tensioner = MeshBuilder()
    tensioner.add_cylinder(Vec3(.009,-.048,-.014),Vec3(.007,-.012,-.012),.012,.012,16)
    tensioner.add_cylinder(Vec3(.007,-.012,-.012),Vec3(0,.002,-.012),.006,.006,12)
    part(stage,valves,"Timing belt tensioner",tensioner^.finish(),m.alloy,idler)
    var outline: List[Vec2] = [Vec2(-.112,-.079),Vec2(-.105,-.113),Vec2(-.078,-.143),
        Vec2(-.041,-.146),Vec2(-.011,-.133),Vec2(.049,-.062),Vec2(.110,.041),
        Vec2(.111,.092),Vec2(.086,.129),Vec2(.047,.143),Vec2(.006,.130),
        Vec2(-.021,.102),Vec2(-.105,-.042)]
    part(stage,castings,"Timing belt guard",extrude(outline,.046,bevel=.006),m.polymer,
         Vec3(center.x,center.y,1.548))


def add_engine(mut stage: Stage3D, m: Finishes):
    var engine = stage.group("Engine")
    var castings = stage.group("Engine castings",parent=engine)
    var rotating = stage.group("Rotating assembly",parent=engine)
    var valves = stage.group("Valvetrain",parent=engine)
    var intake = stage.group("Air induction",parent=engine)

    # Cast walls and ribs surround four actual open bores.
    var block = MeshBuilder()
    for side in range(2):
        var sx = Float32(2*side-1)
        block.add_beveled_box(Vec3(sx*.074,0,0),Vec3(.022,.122,.249),.011)
        for i in range(5):
            block.add_beveled_box(Vec3(sx*.097,-.035,.217-Float32(i)*.108),Vec3(.008,.080,.008),.004)
    for j in range(2):
        block.add_beveled_box(Vec3(0,-.012,Float32(2*j-1)*.238),Vec3(.075,.109,.014),.005)
    part(stage,castings,"Cylinder block",block^.finish(),m.iron,Vec3(0,.859,SHAFT_Z))
    part(stage,castings,"Oil sump",box(.204,.086,.490,bevel=.023),m.iron,Vec3(0,.688,SHAFT_Z))
    part(stage,castings,"Sump drain plug",cylinder(.012,.012,.018,segs=6),m.bright,Vec3(0,.638,1.18))
    part(stage,rotating,"Crankshaft",crank(),m.iron,Vec3(0,SHAFT_Y,SHAFT_Z))

    # Integral flywheel relief and starter ring, immediately ahead of the clutch.
    var fly: List[Vec2] = [Vec2(.002,-.015),Vec2(.105,-.015),Vec2(.107,-.008),Vec2(.132,-.008),
        Vec2(.134,-.016),Vec2(.150,-.016),Vec2(.151,-.011),Vec2(.151,.012),Vec2(.137,.016),
        Vec2(.127,.006),Vec2(.061,.006),Vec2(.052,.018),Vec2(.002,.018)]
    part(stage,rotating,"Flywheel",lathe(fly,48),m.iron,Vec3(0,SHAFT_Y,1.048),Vec3(90,0,0))
    for i in range(2):
        var sx = Float32(i*2-1)
        var label = String("Right") if i == 0 else String("Left")
        part(stage,castings,label+" engine mount",box(.120,.076,.089,bevel=.014),m.rubber,
             Vec3(sx*.145,.717,1.262),Vec3(0,0,-sx*13))
    var dipstick: List[Vec3] = [Vec3(-.093,.778,1.164),Vec3(-.133,.911,1.237),Vec3(-.155,1.020,1.354)]
    pipe(stage,castings,"Oil dipstick guide",dipstick^,.005,m.iron)
    part(stage,castings,"Oil dipstick handle",torus(.012,.004,segs=16,sides=6),m.bronze,
         Vec3(-.155,1.032,1.356),Vec3(87,0,0))

    var crown: List[Vec2] = [Vec2(.005,-.025),Vec2(.042,-.025),Vec2(.045,-.019),Vec2(.045,.003)]
    for n in range(3):
        var y = .004+Float32(n)*.004
        crown.append(Vec2(.045,y))
        crown.append(Vec2(.042,y+.0007))
        crown.append(Vec2(.042,y+.0020))
        crown.append(Vec2(.045,y+.0025))
    crown.append(Vec2(.045,.023))
    crown.append(Vec2(.043,.026))
    crown.append(Vec2(.024,.026))
    crown.append(Vec2(.019,.014))
    crown.append(Vec2(.001,.013))
    var piston = lathe(crown,segs=32)
    var rod_section: List[Vec2] = [Vec2(-.017,-.093),Vec2(.017,-.093),Vec2(.026,-.079),
        Vec2(.025,-.066),Vec2(.010,-.052),Vec2(.006,.057),Vec2(.013,.068),
        Vec2(.013,.081),Vec2(.007,.089),Vec2(-.007,.089),Vec2(-.013,.081),Vec2(-.013,.068),
        Vec2(-.006,.057),Vec2(-.010,-.052),Vec2(-.025,-.066),Vec2(-.026,-.079)]
    var rod = extrude(rod_section,depth=.014,bevel=.002)
    var wall: List[Vec2] = [Vec2(.046,-.075),Vec2(.050,-.075),Vec2(.050,.075),
                             Vec2(.046,.075),Vec2(.046,-.075)]
    var sleeve = lathe(wall,segs=32)
    for i in range(4):
        var suffix = " "+String(i+1)
        var z = 1.43-Float32(i)*.11
        var pin = SHAFT_Y + (THROW if i == 0 or i == 3 else -THROW)
        part(stage,rotating,"Piston"+suffix,piston,m.bright,Vec3(0,pin+ROD,z))
        part(stage,rotating,"Connecting rod"+suffix,rod,m.alloy,Vec3(0,pin+ROD*.5,z))
        part(stage,castings,"Cylinder bore"+suffix,sleeve,m.alloy,Vec3(0,.920,z))

    var head = MeshBuilder()
    head.add_beveled_box(Vec3(0,-.034,0),Vec3(.133,.021,.262),.007)
    for j in range(2):
        head.add_beveled_box(Vec3(Float32(j*2-1)*.113,.005,0),Vec3(.021,.048,.26),.009)
        head.add_beveled_box(Vec3(0,.005,Float32(j*2-1)*.245),Vec3(.115,.042,.015),.008)
    part(stage,castings,"Cylinder head",head^.finish(),m.alloy,Vec3(0,1.052,SHAFT_Z))
    for side in range(2):
        var inlet = side == 0
        var side_name = String("Intake") if inlet else String("Exhaust")
        var sx = Float32(side*2-1)
        part(stage,valves,side_name+" camshaft",cam(Float32(side)*TURN*.125),m.bright,Vec3(sx*.034,1.093,SHAFT_Z))
        for i in range(4):
            for v in range(2):
                var stem = MeshBuilder()
                stem.add_cylinder(Vec3(0,-.029,0),Vec3(0,-.023,0),.017,.014,16)
                stem.add_cylinder(Vec3(0,-.023,0),Vec3(0,.029,0),.003,.003,10)
                var z = 1.43-Float32(i)*.11+Float32(v*2-1)*.020
                part(stage,valves,side_name+" valve "+String(i*2+v+1),stem^.finish(),
                     m.bright,Vec3(sx*.020,1.038,z),Vec3(0,0,-sx*9))
    add_head_cover(stage,castings,m)
    add_timing_drive(stage,castings,valves,m)
    part(stage,rotating,"Crankshaft pulley",cylinder(.092,.092,.031,segs=32),m.iron,Vec3(0,SHAFT_Y,1.586),Vec3(90,0,0))
    part(stage,castings,"Accessory belt tensioner",cylinder(.029,.029,.030),m.iron,Vec3(-.084,.959,1.580),Vec3(90,0,0))
    var belt: List[Vec3] = [Vec3(-.086,.739,1.585),Vec3(-.052,.687,1.585),
        Vec3(.016,.675,1.585),Vec3(.074,.715,1.585),Vec3(.177,.884,1.578),
        Vec3(.187,.915,1.578),Vec3(.167,.935,1.578),Vec3(.016,.972,1.585),
        Vec3(-.080,.987,1.585),Vec3(-.109,.977,1.585),Vec3(-.112,.947,1.585)]
    var belt_center = Vec3(.025,.839,1.585)
    for i in range(len(belt)):
        belt[i] = belt[i]-belt_center
    part(stage,castings,"Auxiliary drive belt",tube(belt,.0085,44,8,closed=True),m.rubber,belt_center)
    part(stage,castings,"Oil filter",cylinder(.047,.047,.102),m.polymer,Vec3(-.145,.824,1.075),Vec3(0,0,-22))
    part(stage,intake,"Intake plenum",cylinder(.047,.047,.470),m.alloy,Vec3(-.199,1.071,SHAFT_Z),Vec3(90,0,0))
    for i in range(4):
        var z = 1.43-Float32(i)*.11
        var branch: List[Vec3] = [Vec3(-.194,1.074,z),Vec3(-.159,1.101,z),Vec3(-.111,1.060,z)]
        pipe(stage,intake,"Intake runner "+String(i+1),branch^,.021,m.alloy)
    part(stage,intake,"Air cleaner housing",cylinder(.105,.107,.221),m.polymer,Vec3(.481,1.032,1.530),Vec3(0,0,90))
    part(stage,intake,"Air cleaner lid",cylinder(.112,.112,.021),m.polymer,Vec3(.599,1.032,1.530),Vec3(0,0,90))
    for i in range(3):
        var a = Float32(i)*TURN/3
        var radial = Vec3(0,cos(a),sin(a))
        var tangent = Vec3(0,-sin(a),cos(a))
        var latch = MeshBuilder()
        for side in range(2):
            var offset = tangent*(Float32(side*2-1)*.008)
            latch.add_cylinder(Vec3(-.018,0,0)+offset,Vec3(.015,0,0)+offset+radial*.006,.002,.002,8)
        latch.add_cylinder(Vec3(.015,0,0)+radial*.006-tangent*.009,
                           Vec3(.015,0,0)+radial*.006+tangent*.009,.0025,.0025,8)
        part(stage,intake,"Air cleaner retaining clip "+String(i+1),latch^.finish(),m.bright,
             Vec3(.585,1.032,1.530)+radial*.108)
    var filter: List[Vec2] = [Vec2(.067,-.096),Vec2(.088,-.096),Vec2(.088,.096),Vec2(.067,.096),Vec2(.067,-.096)]
    part(stage,intake,"Air filter element",lathe(filter,32),m.filter,Vec3(.48,1.032,1.530),Vec3(0,0,90))
    var hose: List[Vec3] = [Vec3(.39,1.035,1.53),Vec3(.32,1.08,1.46),Vec3(.263,1.10,1.37),Vec3(.245,1.04,1.32)]
    pipe(stage,intake,"Compressor inlet hose",hose^,.038,m.rubber)
    part(stage,intake,"Turbocharger compressor housing",torus(.050,.028,segs=28,sides=12),
         m.alloy,Vec3(.247,1.035,1.28),Vec3(90,0,0))
    var charge: List[Vec3] = [Vec3(.29,1.03,1.28),Vec3(.27,1.17,1.21),Vec3(.15,1.208,1.19),
        Vec3(-.13,1.209,1.18),Vec3(-.198,1.17,1.15),Vec3(-.20,1.073,1.12)]
    pipe(stage,intake,"Turbo outlet duct",charge^,.031,m.rubber)
    var band: List[Vec2] = [Vec2(.031,-.0045),Vec2(.033,-.0045),Vec2(.033,.0045),Vec2(.031,.0045),Vec2(.031,-.0045)]
    part(stage,intake,"Compressor outlet hose clamp",lathe(band,24),m.bright,Vec3(.290,1.058,1.273),Vec3(-16,0,0))
    part(stage,intake,"Intake plenum hose clamp",lathe(band,24),m.bright,Vec3(-.200,1.105,1.129),Vec3(16,0,0))


def add_cooling(mut stage: Stage3D, m: Finishes):
    var group = stage.group("Cooling")
    part(stage,group,"Radiator core",ribbed_core(.655,.370,26),m.alloy,Vec3(0,.921,2.017))
    for i in range(2):
        var y = .92+Float32(i*2-1)*.209
        var label = String("Radiator header tank") if i else String("Radiator return tank")
        part(stage,group,label,box(.682,.058,.060,bevel=.014),m.polymer,Vec3(0,y,2.017))
    part(stage,group,"Radiator pressure cap",cylinder(.025,.025,.016,segs=12),m.bright,Vec3(.20,1.169,2.016))
    part(stage,group,"Fan shroud",torus(.199,.022,segs=40,sides=8),m.polymer,Vec3(0,.924,1.897),Vec3(90,0,0))
    var fan = MeshBuilder()
    fan.add_cylinder(Vec3(0,0,-.020),Vec3(0,0,.021),.044,.044,24)
    for i in range(7):
        var a = Float32(i)*TURN/7
        fan.add_beveled_box(Vec3(cos(a)*.110,sin(a)*.110,0),Vec3(.073,.028,.010),.008,
                            Quat.from_euler(.28,0,a+.19))
    part(stage,group,"Cooling fan",fan^.finish(),m.ivory,Vec3(0,.924,1.89))
    part(stage,group,"Fan clutch",cylinder(.048,.044,.100),m.alloy,Vec3(0,.924,1.817),Vec3(90,0,0))
    part(stage,group,"Coolant pump",cylinder(.057,.048,.109),m.alloy,Vec3(0,.924,1.669),Vec3(90,0,0))
    var thermistor = MeshBuilder()
    thermistor.add_cylinder(Vec3(-.019,0,0),Vec3(-.008,0,0),.003,.004,12,u0=.71,u1=.96)
    thermistor.add_cylinder(Vec3(-.008,0,0),Vec3(.002,0,0),.006,.006,16,u0=.71,u1=.96)
    thermistor.add_cylinder(Vec3(.002,0,0),Vec3(.010,0,0),.011,.011,6,u0=.71,u1=.96)
    thermistor.add_beveled_box(Vec3(.019,0,0),Vec3(.010,.008,.006),.002,u0=.04,u1=.28)
    thermistor.add_beveled_box(Vec3(.021,.008,0),Vec3(.004,.002,.004),.001,u0=.04,u1=.28)
    part(stage,group,"Engine coolant temperature sensor",thermistor^.finish(),m.probe,
         Vec3(.133,1.063,1.493))
    var upper: List[Vec3] = [Vec3(.092,1.085,1.52),Vec3(.155,1.135,1.699),Vec3(.183,1.123,1.902),Vec3(.251,1.123,2.017)]
    pipe(stage,group,"Upper radiator hose",upper^,.024,m.rubber)
    var lower: List[Vec3] = [Vec3(0,.924,1.67),Vec3(-.176,.813,1.72),Vec3(-.249,.706,1.82),Vec3(-.23,.713,2.018)]
    pipe(stage,group,"Lower radiator hose",lower^,.026,m.rubber)
    part(stage,group,"Coolant expansion tank",box(.104,.148,.145,bevel=.021),m.ivory,Vec3(.535,1.012,1.82))
    part(stage,group,"Expansion tank cap",cylinder(.024,.024,.018),m.polymer,Vec3(.535,1.095,1.82))


def add_fuel(mut stage: Stage3D, m: Finishes):
    var group = stage.group("Fuel")
    part(stage,group,"Diesel tank",box(.355,.241,.881,bevel=.047),m.iron,Vec3(.30,.474,-.48))
    part(stage,group,"Tank sender unit",cylinder(.062,.062,.021),m.alloy,Vec3(.30,.601,-.515))
    var fill: List[Vec3] = [Vec3(.34,.553,-.887),Vec3(.50,.600,-.969),Vec3(.68,.760,-1.05),Vec3(.83,.869,-1.06)]
    pipe(stage,group,"Fuel filler neck",fill^,.028,m.iron)
    var feed: List[Vec3] = [Vec3(.30,.606,-.53),Vec3(.31,.592,.31),Vec3(.39,.693,.72),
        Vec3(.46,.899,.91),Vec3(.486,1.04,1.004)]
    pipe(stage,group,"Fuel supply line",feed^,.007,m.iron)
    part(stage,group,"Fuel filter and water separator",cylinder(.049,.043,.147),m.ivory,Vec3(.485,1.005,1.008))
    part(stage,group,"Filter priming pump",cylinder(.034,.040,.034),m.polymer,Vec3(.485,1.095,1.008))
    part(stage,group,"High pressure fuel pump",cylinder(.057,.043,.112),m.alloy,Vec3(-.13,.942,1.483),Vec3(90,0,0))
    var to_pump: List[Vec3] = [Vec3(.47,1.070,1.02),Vec3(.285,1.03,.978),Vec3(-.134,1.025,.957),Vec3(-.15,.954,1.46)]
    pipe(stage,group,"Fuel filter outlet hose",to_pump^,.007,m.rubber)
    part(stage,group,"Common fuel rail",cylinder(.015,.015,.419),m.bright,Vec3(-.144,1.12,1.266),Vec3(90,0,0))
    var transducer = MeshBuilder()
    transducer.add_cylinder(Vec3(0,0,.009),Vec3(0,0,-.003),.007,.007,16,u0=.38,u1=.62)
    transducer.add_cylinder(Vec3(0,0,-.003),Vec3(0,0,-.014),.014,.014,6,u0=.38,u1=.62)
    transducer.add_cylinder(Vec3(0,0,-.014),Vec3(0,0,-.023),.012,.010,20,u0=.38,u1=.62)
    transducer.add_beveled_box(Vec3(0,0,-.031),Vec3(.012,.007,.009),.002,u0=.04,u1=.28)
    transducer.add_beveled_box(Vec3(0,.007,-.033),Vec3(.005,.003,.004),.001,u0=.04,u1=.28)
    part(stage,group,"Fuel rail pressure sensor",transducer^.finish(),m.probe,Vec3(-.144,1.12,1.0565))
    # The common leak-off pipe sits under the cover and meets each injector
    # at its return union. The high-pressure supply pipes enter from outside.
    var leakoff = MeshBuilder()
    leakoff.add_cylinder(Vec3(.020,0,-.223),Vec3(.020,0,.165),.003,.003,10)
    for i in range(4):
        var z = .165-Float32(i)*.11
        leakoff.add_cylinder(Vec3(0,0,z),Vec3(.020,0,z),.003,.003,10)
        leakoff.add_cylinder(Vec3(0,-.004,z),Vec3(0,.005,z),.009,.009,6)
    part(stage,group,"Injector leak-off pipe",leakoff^.finish(),m.alloy,Vec3(0,1.128,SHAFT_Z))
    for i in range(4):
        var z = 1.43-Float32(i)*.11
        var suffix = " "+String(i+1)
        part(stage,group,"Fuel injector"+suffix,cylinder(.010,.005,.085,segs=12),m.iron,Vec3(0,1.137,z))
        var high: List[Vec3] = [Vec3(-.144,1.12,z),Vec3(-.137,1.160,z),Vec3(-.102,1.186,z+.014),
                               Vec3(-.037,1.188,z+.014),Vec3(0,1.175,z)]
        pipe(stage,group,"Injector supply pipe"+suffix,high^,.004,m.bright)


def add_exhaust(mut stage: Stage3D, m: Finishes):
    var group = stage.group("Exhaust")
    part(stage,group,"Exhaust manifold",cylinder(.038,.035,.441),m.bronze,Vec3(.165,.992,1.277),Vec3(90,0,0))
    for i in range(4):
        var z = 1.43-Float32(i)*.11
        var port: List[Vec3] = [Vec3(.095,1.035,z),Vec3(.147,1.044,z),Vec3(.164,.989,z-.018)]
        pipe(stage,group,"Exhaust runner "+String(i+1),port^,.021,m.bronze)
    part(stage,group,"Turbocharger turbine housing",torus(.052,.031,segs=24,sides=12),
         m.bronze,Vec3(.247,1.034,1.204),Vec3(90,0,0))
    var down: List[Vec3] = [Vec3(.25,1.039,1.162),Vec3(.264,.873,1.015),Vec3(.295,.722,.924),
                            Vec3(-.080,.486,.75),Vec3(-.29,.424,.20)]
    pipe(stage,group,"Exhaust downpipe",down^,.027,m.bronze)
    part(stage,group,"Oxidation catalyst",cylinder(.065,.063,.241),m.alloy,Vec3(-.29,.424,.079),Vec3(90,0,0))
    var front: List[Vec3] = [Vec3(-.29,.423,-.040),Vec3(-.31,.414,-.314),Vec3(-.306,.400,-.740)]
    pipe(stage,group,"Exhaust centre pipe",front^,.027,m.alloy)
    part(stage,group,"Exhaust silencer",cylinder(.103,.103,.476),m.alloy,Vec3(-.307,.427,-.975),Vec3(90,0,0),Vec3(1.12,1,.78))
    var rear: List[Vec3] = [Vec3(-.307,.427,-1.20),Vec3(-.33,.48,-1.33),Vec3(-.357,.612,-1.53),
                            Vec3(-.398,.481,-1.79),Vec3(-.457,.405,-2.12),Vec3(-.576,.378,-2.55)]
    pipe(stage,group,"Exhaust tailpipe",rear^,.029,m.iron)


def battery_case() -> NativeMesh:
    var mesh = box(.219,.161,.169,bevel=.011)
    for i in range(mesh.vertex_count()):
        if mesh.normals[i*3+1] > .98:
            mesh.texcoords[i*2] = .5 + mesh.positions[i*3]/.219
            mesh.texcoords[i*2+1] = (.5 + mesh.positions[i*3+2]/.169)*.82
        else:
            mesh.texcoords[i*2+1] = .86 + .12*mesh.texcoords[i*2+1]
    return mesh^


def add_electrical(mut stage: Stage3D, m: Finishes):
    var group = stage.group("Electrical")
    part(stage,group,"Starter battery",battery_case(),m.battery,Vec3(-.489,1.026,1.724))
    part(stage,group,"Battery positive terminal",cylinder(.016,.018,.024),m.red,Vec3(-.42,1.118,1.776))
    part(stage,group,"Battery negative terminal",cylinder(.016,.018,.024),m.bright,Vec3(-.56,1.118,1.776))
    var pos: List[Vec3] = [Vec3(-.42,1.126,1.775),Vec3(-.406,1.062,1.623),Vec3(-.311,.91,1.458),Vec3(-.169,.812,1.00)]
    pipe(stage,group,"Starter supply cable",pos^,.008,m.red)
    var neg: List[Vec3] = [Vec3(-.56,1.125,1.776),Vec3(-.58,1.049,1.701),Vec3(-.47,.851,1.679),Vec3(-.385,.651,1.59)]
    pipe(stage,group,"Battery earth strap",neg^,.009,m.rubber)
    part(stage,group,"Engine fuse box",box(.140,.080,.179,bevel=.013),m.polymer,Vec3(-.498,1.045,1.409))
    var starter = MeshBuilder()
    starter.add_cylinder(Vec3(0,0,-.084),Vec3(0,0,.063),.036,.043,20)
    starter.add_cylinder(Vec3(0,.047,-.060),Vec3(0,.047,.045),.023,.023,16)
    part(stage,group,"Starter motor",starter^.finish(),m.iron,Vec3(-.150,.788,1.016))
    var alt = MeshBuilder()
    alt.add_cylinder(Vec3(0,0,-.066),Vec3(0,0,.066),.052,.058,24)
    for i in range(12):
        var a = Float32(i)*TURN/12
        alt.add_beveled_box(Vec3(.054*cos(a),.054*sin(a),0),Vec3(.004,.006,.048),.003,
                            Quat.from_euler(0,0,a))
    part(stage,group,"Alternator",alt^.finish(),m.alloy,Vec3(.157,.907,1.470))
    part(stage,group,"Alternator pulley",cylinder(.031,.031,.031),m.iron,Vec3(.157,.907,1.565),Vec3(90,0,0))
    var loom: List[Vec3] = [Vec3(-.50,1.051,1.408),Vec3(-.333,1.084,1.269),Vec3(-.313,1.121,.93),
        Vec3(-.245,1.137,.798),Vec3(.309,1.113,.794)]
    pipe(stage,group,"Engine wiring loom",loom^,.012,m.loom)
    var harness: List[Vec3] = [Vec3(-.245,1.137,.798),Vec3(-.175,1.141,.953),Vec3(.022,1.162,1.030),
        Vec3(.029,1.168,1.100),Vec3(.029,1.168,1.265),Vec3(.029,1.168,1.430)]
    pipe(stage,group,"Injector wiring harness",harness^,.006,m.loom)
    var plug = MeshBuilder()
    plug.add_cylinder(Vec3(0,-.044,0),Vec3(0,-.015,0),.0025,.0035,10)
    plug.add_cylinder(Vec3(0,-.015,0),Vec3(0,0,0),.005,.005,10)
    plug.add_cylinder(Vec3(0,0,0),Vec3(0,.008,0),.008,.008,6)
    plug.add_cylinder(Vec3(0,.008,0),Vec3(0,.028,0),.0035,.003,10)
    var glow_plug = plug^.finish()
    for i in range(4):
        var suffix = " "+String(i+1)
        var z = 1.430-Float32(i)*.110
        var socket = MeshBuilder()
        socket.add_beveled_box(Vec3(),Vec3(.010,.008,.009),.003)
        socket.add_beveled_box(Vec3(.008,.007,0),Vec3(.007,.003,.005),.002)
        socket.add_cylinder(Vec3(.009,0,0),Vec3(.025,-.012,0),.004,.0035,10)
        part(stage,group,"Injector connector"+suffix,socket^.finish(),m.polymer,Vec3(.004,1.180,z))
        part(stage,group,"Glow plug"+suffix,glow_plug,m.bright,Vec3(-.119,1.080,z+.018),Vec3(0,0,26))
    part(stage,group,"Glow plug busbar",box(.011,.003,.352,bevel=.001),m.alloy,Vec3(-.130,1.103,1.283))
    var glow_feed: List[Vec3] = [Vec3(-.464,1.047,1.406),Vec3(-.337,1.057,1.386),
        Vec3(-.215,1.101,1.469),Vec3(-.130,1.104,1.448)]
    pipe(stage,group,"Glow plug supply cable",glow_feed^,.005,m.loom)
    part(stage,group,"Engine control module",ribbed_core(.137,.110,7),m.alloy,Vec3(.309,1.104,.793))


def add_climate(mut stage: Stage3D, m: Finishes):
    var group = stage.group("Climate")
    part(stage,group,"Air conditioning compressor",cylinder(.058,.060,.127),
         m.alloy,Vec3(-.166,.863,1.436),Vec3(90,0,0))
    part(stage,group,"Condenser core",ribbed_core(.606,.296,24),m.iron,Vec3(0,.912,2.081))
    part(stage,group,"Receiver drier",cylinder(.027,.027,.131),m.alloy,Vec3(.327,.900,2.084))
    var line: List[Vec3] = [Vec3(-.165,.904,1.438),Vec3(-.344,.886,1.671),Vec3(-.363,.947,1.958),
        Vec3(-.305,1.023,2.079)]
    pipe(stage,group,"Compressor discharge line",line^,.009,m.alloy)
    var return_line: List[Vec3] = [Vec3(.326,.944,2.082),Vec3(.424,.898,1.899),Vec3(.392,.878,1.20),
        Vec3(.366,1.021,.844),Vec3(.33,1.047,.534)]
    pipe(stage,group,"Air conditioning liquid line",return_line^,.007,m.alloy)
    part(stage,group,"Heater matrix",ribbed_core(.182,.115,9),m.bronze,Vec3(.089,1.045,.483))
    part(stage,group,"Evaporator",ribbed_core(.142,.136,12),m.alloy,Vec3(.269,1.036,.490))
    part(stage,group,"Cabin blower housing",cylinder(.075,.075,.115),m.polymer,Vec3(.443,1.015,.495))
    var heater: List[Vec3] = [Vec3(.047,1.051,.997),Vec3(.083,1.071,.823),Vec3(.092,1.064,.657),Vec3(.11,1.065,.491)]
    pipe(stage,group,"Heater supply hose",heater^,.014,m.rubber)


def add_powerplant(mut stage: Stage3D, m: Finishes):
    add_engine(stage,m)
    add_cooling(stage,m)
    add_fuel(stage,m)
    add_exhaust(stage,m)
    add_electrical(stage,m)
    add_climate(stage,m)
