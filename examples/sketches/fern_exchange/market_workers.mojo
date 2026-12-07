"""A winding-room hoist and a mobile 35 mm projection booth, at metre scale."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from workshop_finish import chassis_contact, service_enamel
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.sketch import Stage3D
from craft import PI, BRASS, OXIDE, IRON, block, quad, rod
from machines import casing, cylinder, rail, oval, CREAM, GRAPHITE, RUBBER, PETROL, COPPER, STEEL
from market_jobs import GROOVE_RADIUS, DANCER_Z, film_loop_positions, tangent_normal, HOIST_X, HOIST_Z, JIB_REACH, SHEAVE_Y, RACK_Y, SCALE_Y, PROJECT_X, PROJECT_Z, SCREEN_X, SCREEN_Z

comptime WORN=UInt32(0xffad965e)
comptime IVORY=UInt32(0xffe1d7b6)
comptime RED=UInt32(0xffa64532)
comptime PATH="examples/sketches/fern_exchange/"

def carriage(mut m:MeshBuilder,color:UInt32):
    # Cast frame, four split hubs, leaf springs and copper grease cups.
    casing(m,0,.365,0,.95,.18,1.16,.13,.03,GRAPHITE)
    casing(m,0,.535,0,.96,.29,1.08,.12,.054,color)
    for side in range(2):
        var s=Float32(2*side-1)
        for axle in range(2):
            var z=Float32(2*axle-1)*.41
            var p=Vec3(s*.42,.218,z)
            cylinder(m,p,p+Vec3(s*.16,0,0),.216,RUBBER,18)
            cylinder(m,p+Vec3(s*.162,0,0),p+Vec3(s*.18,0,0),.15,GRAPHITE,18)
            cylinder(m,p+Vec3(s*.181,0,0),p+Vec3(s*.21,0,0),.092,color,12)
            for j in range(4):
                var a=Float32(j)*PI*.5
                var b=p+Vec3(s*.18,.116*cos(a),.116*sin(a))
                cylinder(m,b,b+Vec3(s*.02,0,0),.014,WORN,6)
            rod(m,Vec3(s*.40,.368,z*.49),Vec3(s*.49,.235,z),.052,IRON)
        for k in range(6):
            block(m,s*.485,.555,Float32(k)*.071-.17,.021,.125,.034,RUBBER)
        for k in range(2):
            var z=Float32(2*k-1)*.51
            cylinder(m,Vec3(s*.31,.64,z),Vec3(s*.31,.694,z),.035,WORN,8)
    casing(m,0,.713,-.23,.79,.126,.48,.074,.022,CREAM)
    for k in range(6):
        block(m,Float32(k)*.088-.224,.780,-.23,.037,.015,.28,GRAPHITE)

def instrument_eye(mut housing:MeshBuilder,mut glass:MeshBuilder,x:Float32,y:Float32,z:Float32,r:Float32,lens_color:UInt32):
    # Black lens well, brass retaining ring and convex mineral glass.
    var p=Vec3(x,y,z)
    cylinder(housing,p,p+Vec3(0,0,.045),r,GRAPHITE,16)
    cylinder(housing,p+Vec3(0,0,.045),p+Vec3(0,0,.077),r*.92,WORN,16)
    cylinder(housing,p+Vec3(0,0,.077),p+Vec3(0,0,.081),r*.78,RUBBER,16)
    oval(glass,x,y,z+.085,r*.67,r*.67,.018,lens_color)
    oval(glass,x-r*.17,y+r*.26,z+.101,r*.15,r*.10,.003,0xfff0ede2)

def outriggers(mut m:MeshBuilder):
    # A wide diagonal footprint supports the crane's rotating reach.
    for side in range(2):
        var sx=Float32(2*side-1)
        for end in range(2):
            var sz=Float32(2*end-1)
            var hip=Vec3(sx*.42,.37,sz*.34)
            var knuckle=Vec3(sx*.62,.32,sz*.50)
            var pin=Vec3(sx*.71,.23,sz*.60)
            rod(m,hip,knuckle,.076,CREAM)
            rod(m,knuckle,pin,.056,GRAPHITE)
            cylinder(m,pin-Vec3(0,.11,0),pin+Vec3(0,.076,0),.037,STEEL,10)
            for j in range(3):
                var q=pin-Vec3(0,.047*Float32(j),0)
                cylinder(m,q,q+Vec3(0,.016,0),.050,WORN,8)
            cylinder(m,pin-Vec3(0,.186,0),pin-Vec3(0,.12,0),.096,PETROL,10)
            m.add_cylinder(Vec3(pin.x,.008,pin.z),Vec3(pin.x,.068,pin.z),.143,.105,segments=12,color=RUBBER)

def factor_observer(mut shell:MeshBuilder,mut glass:MeshBuilder):
    # The inspection head reads the suspended winding and then the scale.
    casing(shell,0,0,0,.66,.35,.40,.087,.033,IVORY)
    casing(shell,0,-.01,.205,.54,.215,.043,.061,.019,PETROL)
    instrument_eye(shell,glass,-.110,.002,.226,.098,0xfff6b771)
    instrument_eye(shell,glass,.147,-.008,.226,.069,0xff8cabb3)
    casing(shell,0,.126,.169,.64,.055,.22,.041,.014,CREAM)
    for side in range(2):
        var sx=Float32(side*2-1)
        cylinder(shell,Vec3(sx*.304,-.012,0),Vec3(sx*.361,-.012,0),.104,GRAPHITE,14)
        cylinder(shell,Vec3(sx*.361,-.012,0),Vec3(sx*.369,-.012,0),.056,WORN,12)
        rail(shell,Vec3(sx*.242,.146,-.12),Vec3(sx*.284,.234,-.07),Vec3(sx*.255,.163,.078),.019,STEEL)
    for j in range(4):
        block(shell,-.149+Float32(j)*.084,.184,-.06,.051,.014,.15,GRAPHITE)
    cylinder(shell,Vec3(.238,.168,-.112),Vec3(.238,.296,-.112),.017,GRAPHITE,8)
    cylinder(shell,Vec3(.238,.281,-.112),Vec3(.238,.300,-.112),.045,WORN,10)
    cylinder(glass,Vec3(.238,.294,-.112),Vec3(.238,.355,-.112),.038,0xfff5c57b,12)

def build_factor(mut stage:Stage3D,cz:Float32) raises:
    var frame=MeshBuilder()
    var jib=MeshBuilder()
    var cable=MeshBuilder()
    var magnet=MeshBuilder()
    var winding=MeshBuilder()
    var pointer=MeshBuilder()
    var head=MeshBuilder()
    var eyes=MeshBuilder()
    var sheave=MeshBuilder()
    var pan=MeshBuilder()
    var origin=Vec3(HOIST_X,0,cz+HOIST_Z)
    chassis_contact(stage,origin,.50,.41)
    carriage(frame,0xff96713f)
    outriggers(frame)
    # Offset observer on a mast with a protected cable loom and bellows.
    var eye_pivot=Vec3(-.45,1.27,.45)
    rod(frame,Vec3(-.27,.69,.32),eye_pivot-Vec3(0,.14,0),.073,PETROL)
    for j in range(4):
        var q=eye_pivot-Vec3(0,.26-.04*Float32(j),0)
        cylinder(frame,q,q+Vec3(0,.023,0),.108,GRAPHITE,12)
    rail(frame,Vec3(-.45,.69,.02),Vec3(-.63,.89,.23),eye_pivot-Vec3(0,.15,0),.032,COPPER)
    factor_observer(head,eyes)
    # Rack and scale lie on opposite sides of the slew bearing.
    for i in range(2):
        var z=Float32(1-2*i)*JIB_REACH
        var h=RACK_Y if i==0 else SCALE_Y
        for k in range(4):
            var px=Float32(2*(k%2)-1)*.34
            var pz=z+Float32(2*(k//2)-1)*.34
            var leg=h if i==0 else h-.215
            block(frame,px,leg*.48,pz,.10,leg*.95,.10,OXIDE)
        if i==0:
            block(frame,0,h-.065,z,.82,.13,.82,WORN)
        else:
            block(frame,0,h-.22,z,.82,.095,.82,GRAPHITE)
            block(pan,0,-.051,0,.85,.102,.85,STEEL)
            for k in range(4):
                var px=Float32(2*(k%2)-1)*.27
                var pz=Float32(2*(k//2)-1)*.27
                cylinder(frame,Vec3(px,h-.22,z+pz),Vec3(px,h-.096,z+pz),.044,IRON,10)
                for c in range(3):
                    var y=h-.192+.035*Float32(c)
                    cylinder(frame,Vec3(px,y,z+pz),Vec3(px,y+.014,z+pz),.070,WORN,10)
        block(frame,0,.11,z,.77,.09,.75,GRAPHITE)
    # The outboard dial faces the aisle, clear of the carriage behind it.
    var dial=Vec3(-.44,.61,-JIB_REACH+.395)
    rod(frame,Vec3(-.32,.43,-JIB_REACH+.22),dial,.072,GRAPHITE)
    cylinder(frame,dial,dial+Vec3(0,0,.065),.193,BRASS,20)
    cylinder(frame,dial+Vec3(0,0,.067),dial+Vec3(0,0,.078),.164,IVORY,20)
    for i in range(9):
        var a=Float32(i-4)*.30
        var d=Vec3(sin(a),cos(a),0)
        rod(frame,dial+Vec3(0,0,.081)+d*.124,dial+Vec3(0,0,.081)+d*.155,.007,GRAPHITE)
    rod(pointer,Vec3(0,0,0),Vec3(-.08,.108,0),.012,RED)
    cylinder(frame,Vec3(0,.63,0),Vec3(0,.86,0),.32,PETROL,16)
    cylinder(frame,Vec3(0,.814,0),Vec3(0,.876,0),.335,BRASS,20)
    for j in range(18):
        var a=Float32(j)*2*PI/18
        var p=Vec3(.333*cos(a),.847,.333*sin(a))
        cylinder(frame,p-Vec3(0,.03,0),p+Vec3(0,.03,0),.032,GRAPHITE,6)
    # Ribbed heat exchanger and pressure canister on the rear deck.
    casing(frame,0,.568,-.572,.71,.27,.118,.032,.014,CREAM)
    for j in range(8):
        block(frame,-.295+Float32(j)*.082,.583,-.644,.028,.17,.035,GRAPHITE)
    var reservoir=Vec3(.42,.775,.087)
    cylinder(frame,reservoir-Vec3(0,0,.185),reservoir+Vec3(0,0,.185),.121,PETROL,14)
    for j in range(2):
        var end=reservoir+Vec3(0,0,Float32(2*j-1)*.145)
        cylinder(frame,end,end+Vec3(0,0,.025),.13,STEEL,14)
    rail(frame,reservoir+Vec3(0,0,.18),Vec3(.55,.815,.45),Vec3(.307,.90,.26),.025,COPPER)
    # Telescoping A-frame, twin sideplates, wire drum and outboard sheave.
    casing(jib,0,.937,-.12,.66,.19,.77,.08,.029,CREAM)
    casing(jib,0,1.142,-.38,.59,.27,.36,.06,.025,WORN)
    for i in range(2):
        var s=Float32(2*i-1)
        var shoulder=Vec3(s*.185,.988,.13)
        var knuckle=Vec3(s*.136,1.96,.42)
        var tip=Vec3(s*.099,SHEAVE_Y,JIB_REACH-GROOVE_RADIUS)
        rod(jib,shoulder,knuckle,.099,PETROL)
        rod(jib,knuckle,tip,.079,CREAM)
        rod(jib,Vec3(s*.186,.99,-.27),Vec3(s*.14,1.55,.14),.058,GRAPHITE)
        rod(jib,Vec3(s*.14,1.55,.14),knuckle,.033,STEEL)
        rod(jib,Vec3(s*.115,1.22,-.35),tip+Vec3(0,.068,0),.012,GRAPHITE)
        cylinder(jib,knuckle-Vec3(.034,0,0),knuckle+Vec3(.034,0,0),.105,BRASS,12)
    # Flanged sheave keyed to the paid-out line. Its contrasting spokes
    # distinguish its roll from the yaw of the outer jib.
    cylinder(sheave,Vec3(-.12,0,0),Vec3(.12,0,0),.091,GRAPHITE,16)
    for i in range(2):
        var x=Float32(2*i-1)*.116
        cylinder(sheave,Vec3(x-.013,0,0),Vec3(x+.013,0,0),.126,WORN,16)
        for j in range(5):
            var a=Float32(j)*2*PI/5
            var q=Vec3(x+Float32(2*i-1)*.017,.075*cos(a),.075*sin(a))
            cylinder(sheave,q,q+Vec3(.006,0,0),.028,GRAPHITE,8)
    for j in range(3):
        var f=Float32(j)/3
        var h=.988+f*.972
        var q=Vec3(-.177,h,.13+f*.29)
        rod(jib,q,q+Vec3(.333,.32,.10),.027,WORN)
    rail(jib,Vec3(-.245,1.05,-.23),Vec3(-.33,1.37,-.24),Vec3(-.16,1.87,.34),.024,RUBBER)
    rail(jib,Vec3(.245,1.05,-.23),Vec3(.32,1.37,-.24),Vec3(.16,1.87,.34),.022,COPPER)
    for j in range(6):
        var x=Float32(j)*.055-.143
        cylinder(jib,Vec3(x,1.28,-.32),Vec3(x+.036,1.28,-.32),.119,GRAPHITE,12)
    rod(cable,Vec3(0,0,0),Vec3(0,-1,0),.018,RUBBER)
    # A pinned yoke and two lifting lugs separate the cable from the bell.
    for side in range(2):
        var s=Float32(2*side-1)
        rod(magnet,Vec3(s*.128,.010,0),Vec3(s*.035,.153,0),.025,STEEL)
    cylinder(magnet,Vec3(-.061,.144,0),Vec3(.061,.144,0),.029,COPPER,10)
    magnet.add_cylinder(Vec3(0,.095,0),Vec3(0,-.005,0),.065,.202,segments=16,color=GRAPHITE)
    cylinder(magnet,Vec3(0,-.002,0),Vec3(0,-.031,0),.199,WORN,16)
    # Vertical winding bobbin with steel cheeks and a close-set copper winding.
    for k in range(2):
        var h=Float32(k)*.323
        cylinder(winding,Vec3(0,h,0),Vec3(0,h+.037,0),.32,STEEL,20)
    cylinder(winding,Vec3(0,.037,0),Vec3(0,.324,0),.266,COPPER,20)
    # A continuous helical winding, with its tucked end visible at the flange.
    var previous=Vec3(.269,.048,0)
    for k in range(1,113):
        var u=Float32(k)/112
        var a=u*PI*14
        var q=Vec3(.269*cos(a),.048+.26*u,.269*sin(a))
        rod(winding,previous,q,.020,0xffc8895c)
        previous=q
    rail(winding,previous,Vec3(.344,.316,.016),Vec3(.319,.128,.115),.018,COPPER)
    var eye_glass=mat_emissive(Vec3(.98,.85,.65),1.02)
    _=stage.add(head^.finish(),service_enamel(stage,Vec3(.96,.95,.88)),pos=origin+eye_pivot,rot_deg=Vec3(4,-44,0),name="Factor measuring head")
    _=stage.add(eyes^.finish(),eye_glass,pos=origin+eye_pivot,rot_deg=Vec3(4,-44,0),cast_shadows=False,name="Factor amber optics")
    var enamel=service_enamel(stage,Vec3(.94,.90,.83))
    var brass=mat_pbr(Vec3(.97,.93,.86),roughness=.36,metallic=.59)
    _=stage.add(frame^.finish(),enamel,pos=origin,name="Factor weighmaster")
    _=stage.add(jib^.finish(),enamel,pos=origin,name="Factor slewing jib")
    _=stage.add(pan^.finish(),brass,pos=origin+Vec3(0,SCALE_Y,-JIB_REACH),name="Factor scale pan")
    _=stage.add(sheave^.finish(),brass,pos=origin+Vec3(0,SHEAVE_Y,JIB_REACH-GROOVE_RADIUS),name="Factor cable sheave")
    var load=origin+Vec3(0,0,JIB_REACH)
    _=stage.add(cable^.finish(),brass,pos=load+Vec3(0,SHEAVE_Y,0),scale=Vec3(1,SHEAVE_Y-RACK_Y-.535,1),name="Factor hoist cable")
    _=stage.add(magnet^.finish(),brass,pos=load+Vec3(0,RACK_Y+.391,0),name="Factor lifting magnet")
    _=stage.add(winding^.finish(),brass,pos=load+Vec3(0,RACK_Y,0),name="Factor copper winding")
    _=stage.add(pointer^.finish(),brass,pos=origin+dial+Vec3(0,0,.088),name="Factor scale pointer")

def reel_point(x:Float32,r:Float32,a:Float32)->Vec3:
    return Vec3(x,r*cos(a),r*sin(a))

def film_reel(mut m:MeshBuilder,r:Float32,pack:Float32):
    cylinder(m,Vec3(-.038,0,0),Vec3(.038,0,0),pack,0xff51463d,32)
    for flange in range(2):
        var sign=Float32(2*flange-1)
        var x=sign*.056
        # Stamped flanges with wide tapered webs and a folded outer lip.
        for k in range(32):
            var a=Float32(k)*2*PI/32
            var b=Float32(k+1)*2*PI/32
            quad(m,reel_point(x,r,a),reel_point(x,r,b),reel_point(x,r-.024,b),reel_point(x,r-.024,a),STEEL)
            quad(m,reel_point(x,r,b),reel_point(x,r,a),reel_point(x-sign*.018,r,a),reel_point(x-sign*.018,r,b),GRAPHITE)
        for k in range(5):
            var a=Float32(k)*2*PI/5
            quad(m,reel_point(x,.072,a-.24),reel_point(x,r-.014,a+.10),reel_point(x,r-.014,a+.30),reel_point(x,.072,a+.35),IVORY)
            rod(m,reel_point(x+sign*.003,.103,a+.10),reel_point(x+sign*.003,r-.043,a+.19),.009,WORN)
        cylinder(m,Vec3(x-.014,0,0),Vec3(x+.014,0,0),.085,GRAPHITE,14)
    cylinder(m,Vec3(-.09,0,0),Vec3(-.068,0,0),.044,RED,12)
    rod(m,Vec3(-.094,-.015,-.044),Vec3(-.094,.015,.044),.010,STEEL)

def film_strip(mut m:MeshBuilder,a:Vec3,b:Vec3,color:UInt32):
    var edge=Vec3(.0175,0,0)
    quad(m,a-edge,a+edge,b+edge,b-edge,color)

def projection_observer(mut m:MeshBuilder):
    casing(m,0,0,0,.56,.31,.33,.074,.026,IVORY)
    casing(m,0,-.018,.161,.50,.226,.055,.057,.010,PETROL)
    for j in range(2):
        var x=Float32(-.095 if j==0 else .139)
        var r=Float32(.114 if j==0 else .064)
        var p=Vec3(x,-.011,.177)
        cylinder(m,p,p+Vec3(0,0,.058),r,GRAPHITE,18)
        cylinder(m,p+Vec3(0,0,.056),p+Vec3(0,0,.086),r*.94,WORN,18)
        cylinder(m,p+Vec3(0,0,.086),p+Vec3(0,0,.091),r*.79,RUBBER,18)
        oval(m,x,-.011,.272,r*.70,r*.72,.020,0xff88cbd0)
        oval(m,x-.022,.016,.289,.013,.009,.004,IVORY)
    # Asymmetric folding finder hood and a rocking side thumbwheel.
    casing(m,-.038,.131,.126,.54,.060,.20,.026,.014,CREAM)
    block(m,-.235,.078,.196,.044,.100,.11,CREAM)
    cylinder(m,Vec3(.264,-.008,0),Vec3(.31,-.008,0),.078,GRAPHITE,12)
    for j in range(8):
        var a=Float32(j)*PI/4
        var p=Vec3(.301,-.008+.064*cos(a),.064*sin(a))
        rod(m,p,p+Vec3(.016,0,0),.012,STEEL)

def projection_lens(mut m:MeshBuilder):
    cylinder(m,Vec3(0,0,-.28),Vec3(0,0,.08),.104,GRAPHITE,18)
    for k in range(4):
        var z= -.100-.053*Float32(k)
        cylinder(m,Vec3(0,0,z-.013),Vec3(0,0,z+.006),.125+.009*Float32(k),WORN,20)
    # Helical focusing grip, front optical well and coated glass.
    for k in range(12):
        var a=Float32(k)*PI/6
        rod(m,Vec3(.126*cos(a),.126*sin(a),-.138),Vec3(.139*cos(a+.34),.139*sin(a+.34),-.199),.012,GRAPHITE)
    cylinder(m,Vec3(0,0,-.296),Vec3(0,0,-.264),.155,GRAPHITE,22)
    cylinder(m,Vec3(0,0,-.301),Vec3(0,0,-.296),.13,WORN,22)
    oval(m,0,0,-.300,.109,.109,.016,0xffa7cbb4)

def build_blower(mut rotor:MeshBuilder,mut housing:MeshBuilder,center:Vec3):
    cylinder(housing,center-Vec3(0,0,.054),center-Vec3(0,0,.017),.173,GRAPHITE,18)
    for j in range(7):
        var a=Float32(j)*2*PI/7
        var b=a+.44
        var c=a+.75
        quad(rotor,Vec3(.036*cos(a),.036*sin(a),0),Vec3(.138*cos(b),.138*sin(b),.008),Vec3(.139*cos(c),.139*sin(c),.012),Vec3(.060*cos(c),.060*sin(c),-.006),WORN)
    cylinder(rotor,Vec3(0,0,-.012),Vec3(0,0,.026),.038,RED,12)
    for j in range(5):
        var x=.062*Float32(j-2)
        var h=Float32(.09 if j==0 or j==4 else .138)
        rod(housing,center+Vec3(x,-h,.035),center+Vec3(x,h,.035),.007,STEEL)
    for j in range(15):
        var a=Float32(j)*2*PI/15
        var b=Float32(j+1)*2*PI/15
        rod(housing,center+Vec3(.158*cos(a),.158*sin(a),.034),center+Vec3(.158*cos(b),.158*sin(b),.034),.010,STEEL)

def build_projectionist(mut stage:Stage3D,cz:Float32) raises:
    var body=MeshBuilder()
    var supply=MeshBuilder(double_sided=True)
    var takeup=MeshBuilder(double_sided=True)
    var claw=MeshBuilder()
    var observer=MeshBuilder()
    var lens=MeshBuilder()
    var dancer=MeshBuilder()
    var loop_mesh=MeshBuilder(double_sided=True)
    var rotor=MeshBuilder(double_sided=True)
    var screen=MeshBuilder(double_sided=True)
    var frame=MeshBuilder()
    var origin=Vec3(PROJECT_X,0,cz+PROJECT_Z)
    chassis_contact(stage,origin,.50,.41)
    carriage(body,0xff62786b)
    casing(body,0,1.05,0,.59,.69,.73,.094,.032,PETROL)
    casing(body,0,1.34,-.18,.70,.43,.78,.13,.040,CREAM)
    casing(body,0,1.355,.23,.56,.34,.26,.066,.019,GRAPHITE)
    var head_pivot=Vec3(-.22,1.54,.623)
    var fork=Vec3(-.22,1.40,.623)
    rail(body,Vec3(-.105,.85,.44),Vec3(-.125,.96,.68),fork,.060,PETROL)
    rail(body,Vec3(.004,.92,.51),Vec3(-.027,1.29,.77),fork,.025,COPPER)
    for j in range(4):
        var p=fork+Vec3(0,Float32(j)*.026-.05,0)
        cylinder(body,p,p+Vec3(0,.018,0),.085,GRAPHITE,12)
    projection_observer(observer)
    # An optical bench carries a travelling focus sleeve on axis to the screen.
    var barrel=Vec3(0,1.37,-.53)
    projection_lens(lens)
    cylinder(body,barrel-Vec3(0,0,.045),barrel+Vec3(0,0,.13),.145,PETROL,18)
    block(body,0,1.177,-.64,.23,.060,.46,GRAPHITE)
    for j in range(2):
        var x=Float32(j*2-1)*.095
        cylinder(body,Vec3(x,1.229,-.47),Vec3(x,1.229,-.81),.022,STEEL,10)
    var fan_pos=Vec3(.054,1.326,.419)
    build_blower(rotor,body,fan_pos)
    rail(body,Vec3(.181,1.25,.421),Vec3(.26,.96,.534),Vec3(.31,.851,.223),.023,RUBBER)
    casing(body,.20,.874,.219,.255,.20,.34,.036,.020,WORN)
    rail(body,Vec3(.18,1.54,-.37),Vec3(.35,1.80,-.24),Vec3(.18,1.54,.02),.025,GRAPHITE)
    var upper=Vec3(-.38,1.91,-.25)
    var lower=Vec3(-.38,.992,.39)
    rod(body,Vec3(-.24,1.46,.13),upper,.058,GRAPHITE)
    rod(body,Vec3(-.24,.90,.06),lower,.061,GRAPHITE)
    film_reel(supply,.358,.30)
    film_reel(takeup,.26,.18)
    for j in range(7):
        block(body,.01,1.577,-.42+Float32(j)*.072,.38,.021,.037,GRAPHITE)
    var thread=Vec3(-.38,1.37,-.14)
    var guide=tangent_normal(thread.y-upper.y,thread.z-upper.z,.30,.105,1)
    var tangent=Vec3(0,guide[0],guide[1])
    var entry=thread+tangent*.105
    var inlet=upper+tangent*.30
    var strip_mesh=MeshBuilder(double_sided=True)
    film_strip(strip_mesh,inlet,entry,0xff6e5946)
    for j in range(9):
        var u=Float32(j)/9
        var a=inlet+(entry-inlet)*u+Vec3(-.013,.0006,0)
        var b=a+(entry-inlet)*.044
        quad(strip_mesh,a-Vec3(.002,0,0),a+Vec3(.002,0,0),b+Vec3(.002,0,0),b-Vec3(.002,0,0),0xffc4b3a0)
    rod(body,thread+Vec3(.10,.046,-.116),entry+Vec3(0,0,-.026),.032,WORN)
    cylinder(body,entry-Vec3(.03,0,.019),entry+Vec3(.03,0,-.019),.026,STEEL,12)
    # The guide drum bears against the film. The shutter's outboard timing gear
    # runs on its own spindle, with a clearance gap beside the celluloid.
    cylinder(body,thread-Vec3(.026,0,0),thread+Vec3(.031,0,0),.105,GRAPHITE,20)
    cylinder(claw,Vec3(-.057,0,0),Vec3(-.040,0,0),.105,BRASS,18)
    for i in range(12):
        var a=Float32(i)*PI/6
        var p=Vec3(-.061,.099*cos(a),.099*sin(a))
        cylinder(claw,p,p+Vec3(.025,0,0),.017,GRAPHITE,8)
    for j in range(3):
        var a=Float32(j)*2*PI/3
        rod(claw,reel_point(-.068,.031,a),reel_point(-.068,.087,a+.23),.016,WORN)
    var pivot=Vec3(-.38,1.34,DANCER_Z)
    var roller=Vec3(0,-.15,.16)
    rod(dancer,Vec3(.054,0,0),roller+Vec3(.054,0,0),.027,STEEL)
    cylinder(dancer,Vec3(.073,0,0),Vec3(.023,0,0),.039,WORN,10)
    cylinder(dancer,roller-Vec3(.03,0,0),roller+Vec3(.073,0,0),.034,WORN,12)
    var initial_loop=film_loop_positions(0)
    for i in range(4):
        var k=i*12
        var a=Vec3(-.38,initial_loop[k+1],initial_loop[k+2])
        var b=Vec3(-.38,initial_loop[k+7],initial_loop[k+8])
        film_strip(loop_mesh,a,b,0xff6e5946)
    var display=Vec3(SCREEN_X,1.43,cz+SCREEN_Z)
    var half=Vec3(.74,0,.40)
    var up=Vec3(0,.53,0)
    var n=Vec3(-.475,0,.880)
    var a=display-half-up
    var b=display+half-up
    var c=display+half+up
    var d=display-half+up
    var k=screen.add_vertex(a,n,.001,.331)
    _=screen.add_vertex(b,n,.249,.331)
    _=screen.add_vertex(c,n,.249,.002)
    _=screen.add_vertex(d,n,.001,.002)
    screen.add_quad(k,k+1,k+2,k+3)
    for i in range(2):
        var s=Float32(2*i-1)
        var end=display+half*s
        rod(frame,end-up-Vec3(0,.80,0),end+up+Vec3(0,.06,0),.039,WORN)
        var foot=end-up-Vec3(0,.841,0)
        rod(frame,foot-n*.28,foot+n*.28,.042,GRAPHITE)
        rod(frame,display-half+up*s,display+half+up*s,.042,GRAPHITE)
    var enamel=service_enamel(stage,Vec3(.97,.93,.85))
    var metal=mat_pbr(Vec3(.92,.89,.81),roughness=.39,metallic=.55)
    var film=mat_pbr(Vec3(.95,.92,.79),roughness=.93,albedo_tex=stage.load_texture(String(PATH)+"swan-film.png"))
    film.asset.emissive=Vec3(.92,.84,.62)
    _=stage.add(body^.finish(),enamel,pos=origin,name="Arcade projectionist")
    var optic=mat_pbr(Vec3(.98,.97,.90),roughness=.26,metallic=.32)
    _=stage.add(observer^.finish(),optic,pos=origin+head_pivot,rot_deg=Vec3(4,-51,0),name="Projectionist focus observer")
    _=stage.add(lens^.finish(),optic,pos=origin+barrel,rot_deg=Vec3(1.36,-6.12,0),name="Projectionist lens carrier")
    _=stage.add(dancer^.finish(),metal,pos=origin+pivot,name="Projectionist film dancer")
    _=stage.add(rotor^.finish(),metal,pos=origin+fan_pos,name="Projectionist blower")
    _=stage.add(loop_mesh^.finish(),metal,pos=origin,name="Projectionist gate loop")
    _=stage.add(strip_mesh^.finish(),metal,pos=origin,name="Projectionist gate feed")
    _=stage.add(supply^.finish(),metal,pos=origin+upper,name="Theatre supply reel")
    _=stage.add(takeup^.finish(),metal,pos=origin+lower,name="Theatre take-up reel")
    _=stage.add(claw^.finish(),metal,pos=origin+thread,name="Theatre shutter spindle")
    _=stage.add(frame^.finish(),metal,name="Theatre screen tripod")
    _=stage.add(screen^.finish(),film,cast_shadows=False,name="Theatre projected swan")
    _=stage.spot_light(origin+Vec3(.041,1.379,-.91),display,Vec3(1,.86,.63),7,4.4,12,19)
