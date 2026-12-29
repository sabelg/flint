"""Aspen clubhouse fit-out, dimensioned in metres in the existing local frame.

The public event and retail photographs constrain the finishes and furniture.
Aisles and distances between rooms are an independent, walkable interpretation.
"""
from std.math import sin, cos, abs
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.assets.meshlet import weld_positions
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import check_assembly_mating, MatingContract, translate_mesh
from flint.procedural.shapes import box
from flint.render.unrender_fit import audit_walk_clearance
from estate import Site, PI, BRASS, IVORY, FIR, INK, OAK, rnd, turn
from houses import planter
from fitted_plan import service_wing, shop_core

comptime MAPLE=0xD8AC79
comptime WINE=0x8D3541
comptime WALNUT=0x523228
comptime STEEL=0x343033
comptime CARPET=24
comptime SLATS=25
comptime POLISH=26
comptime PLASTER=27
comptime KNIT=28
comptime OPAL=29
comptime PANEL=30
comptime TOP=Float32(1.075)
comptime LIP=Float32(0.088)
comptime AISLE=Float32(1.63)
comptime RACK=Float32(1.22)

def audit_club_rooms() raises:
    # Shared dimensions for the casework and the first pair of freestanding rails.
    var base=box(6.34,TOP-LIP,0.638)
    var counter=box(6.57,LIP,0.87)
    var near=box(1.44,1.71,RACK)
    var far=box(1.44,1.71,RACK)
    translate_mesh(base,Vec3(0,(TOP-LIP)/2,-4.07))
    translate_mesh(counter,Vec3(0,TOP-LIP/2,-4.07))
    translate_mesh(near,Vec3(0,0.855,-AISLE))
    translate_mesh(far,Vec3(0,0.855,AISLE))
    var parts:List[NativeMesh]=[base^,counter^,near^,far^]
    for i in range(len(parts)):
        ref mesh=parts[i]
        var weld=weld_positions(mesh)
        for j in range(len(mesh.indices)):mesh.indices[j]=weld[0][mesh.indices[j]]
        if not inspect_mesh_topology(mesh).watertight:raise Error("open casework")
        for v in mesh.positions:
            if abs(v)>5:raise Error("fixture envelope")
    var names:List[String]=["case","top","near","far"]
    var joints:List[MatingContract]=[MatingContract.flush("case","top"),MatingContract.clearance("near","far",1.97,2.13)]
    var fit=check_assembly_mating(parts,names,joints,require_watertight=True)
    var path:List[Vec3]=[Vec3(-2,0,0),Vec3(2,0,0)]
    var walk=audit_walk_clearance(path,parts,names)
    if not fit.passed or not walk.passed:raise Error("club casework or central aisle")
    print("Counter, shop aisle",walk.samples_checked,AISLE*2-RACK)

def envelope(mut s:Site):
    # Ground finishes sit over the shared collision slab, without altering the sills.
    for x,z,w,d in [(Float32(-8.65),Float32(-2.055),Float32(13.02),Float32(8.61)),
                    (Float32(-11.455),Float32(3.9),Float32(7.41),Float32(3.30)),
                    (Float32(-2.73),Float32(3.9),Float32(1.18),Float32(3.30)),
                    (Float32(-8.65),Float32(5.955),Float32(13.02),Float32(0.81))]:
        s.put(x,0.008,z,w,0.016,d,0xAD926E,CARPET)
    for sign in [-1,1]:
        var t=Float32(sign)
        s.put(t*2.169,0.024,0,0.13,0.024,2.651,BRASS,2)
        s.put(-8.657,3.126,t*6.294,13.031,0.745,0.09,WINE,PLASTER)
        s.put(8.657,3.126,t*6.294,13.031,0.745,0.09,MAPLE,PANEL)
        for wing in [-1,1]:
            var x=Float32(wing)*8.657
            s.put(x,2.773,t*6.232,13.084,0.09,0.119,OAK,1)
            s.put(x,0.405,t*6.292,13.084,0.799,0.102,MAPLE,PANEL)
            s.put(x,0.787,t*6.217,13.084,0.119,0.156,WALNUT,1)
            s.put(x,0.09,t*6.225,13.083,0.155,0.124,WALNUT,1)
            var xx=Float32(wing)*2.188
            s.put(xx,1.801,t*3.847,0.063,3.616,5.02,MAPLE,PANEL)
            s.put(xx,0.105,t*3.847,0.127,0.18,5.02,WALNUT,1)
            s.put(xx,1.28,t*1.341,0.21,2.56,0.119,OAK,1)
        s.put(t*2.187,3.067,0,0.081,1.025,2.75,MAPLE,PANEL)
        s.put(t*2.144,2.541,0,0.273,0.142,2.802,OAK,1)
        # Sloped plaster over the dining room. The ridge remains within the roof.
        s.put(8.66,4.738,t*3.195,13.205,0.126,6.942,0xDA8871,PLASTER,0,0,t*0.362)
        s.put(8.66,3.504,t*6.235,13.135,0.18,0.252,0xAA714B,1)
        s.put(8.66,3.602,t*6.128,13.135,0.052,0.067,0xFFBD79,OPAL)
        s.put(8.66,0.957,t*6.292,13.04,0.311,0.105,MAPLE,PANEL)
        for i in range(10):
            var z=t*(0.326+Float32(i)*0.643)
            var h=2.47-abs(z)*0.379
            for x in [Float32(2.173),Float32(15.142)]:
                s.put(x,3.49+h/2,z,0.109,h,0.648,0xDA8871,PLASTER)
    s.put(-15.126,1.344,0,0.078,2.688,12.72,0xEBBE89,SLATS)
    s.put(-15.124,3.121,0,0.083,0.926,12.711,WINE,PLASTER)
    s.put(-15.039,2.671,0,0.109,0.069,12.709,0xA5784D,1)
def bar_case(mut s:Site):
    s.solid(9.991,(TOP-LIP)/2,-4.07,6.34,TOP-LIP,0.638,MAPLE,PANEL)
    s.put(9.991,TOP-LIP/2,-4.07,6.57,LIP,0.87,0x884630,POLISH,3)
    s.solid(6.986,0.496,-4.968,0.603,0.992,1.526,MAPLE,PANEL)
    s.put(7.009,TOP-LIP/2,-5.075,0.665,LIP,1.157,0x884630,POLISH,3)
    s.solid(9.716,0.491,-5.886,7.293,0.982,0.761,0x4D3024,1)
    s.put(9.716,1.023,-5.869,7.386,0.084,0.83,WALNUT,POLISH)
    s.put(9.716,2.138,-6.084,7.348,2.183,0.154,WALNUT,1)

def pro_case(mut s:Site):
    s.solid(-12.032,0.496,-1.89,0.792,0.992,5.179,MAPLE,SLATS)
    s.put(-12.032,1.031,-1.89,0.954,0.078,5.248,0xE7C9A1,POLISH,3)
    for sign in [-1,1]:
        var t=Float32(sign)
        if sign<0:s.solid(-10.768,0.524,t*4.981,2.316,1.048,1.417,MAPLE,SLATS)
        for k in range(2):
            if sign>0 and k==0:continue
            var x= -5.814-Float32(k)*3.171
            var z=t*AISLE if sign<0 else Float32(1.379)
            s.volume(x,0.861,z,1.44,1.71,RACK)
            s.put(x,0.093,z,1.417,0.15,RACK,0xEAC698,PANEL,3)
            s.put(x,0.872,z,0.173,1.562,0.246,MAPLE,1)

def club_rooms(mut s:Site):
    envelope(s)
    shop_core(s)
    service_wing(s)
    pro_case(s)
    pro_merchandise(s)
    grill(s)
    service_details(s)

def cap(mut s:Site,x:Float32,y:Float32,z:Float32,c:Int,a:Float32):
    var brim=turn(0,0.126,a)
    s.put(x,y+0.066,z,0.236,0.151,0.224,c,KNIT,2,a)
    s.put(x+brim.x,y+0.023,z+brim.z,0.209,0.027,0.169,c,KNIT,2,a)
    s.put(x,y+0.141,z,0.027,0.015,0.027,c,8,2)
    s.put(x+brim.x*0.85,y+0.077,z+brim.z*0.85,0.044,0.043,0.015,IVORY,8,2,a)

def shirt(mut s:Site,x:Float32,y:Float32,z:Float32,c:Int,a:Float32,id:Int):
    var length=0.675+rnd(id+175)*0.113
    var base=s.origin
    var rot=s.rot
    s.origin=s.pos(x,y,z)
    s.rot+=a
    s.put(0,-length*0.5,0,0.777,length,0.113,c,KNIT,8,0,0,0,Float32(id%7))
    s.put(0,0.064,0,0.018,0.149,0.018,0xB2A987,2,1)
    for j in [-1,1]:
        var v=Float32(j)
        s.beam(0,0.021,0,v*0.231,-0.064,0,0.022,MAPLE,1)
        s.put(v*0.051,-0.032,0.043,0.091,0.102,0.026,c,8,3,0,0,v*0.482)
    s.put(0,-0.107,0.045,0.028,0.108,0.009,c,8)
    for j in range(2):
        s.put(0,-0.087-Float32(j)*0.046,0.055,0.012,0.012,0.012,IVORY,0,2)
    s.put(0.134,-0.174,0.052,0.032,0.043,0.011,IVORY,8,2,0,0,-0.45)
    s.rot=rot
    s.origin=base

def pro_merchandise(mut s:Site):
    var colors:List[Int]=[0xA0D7F3,0xF2F3EC,0xC5D4DF,0x15293A,0x44769E,0xE7A5B0,0x26ADC4,0xA5C99F,0x344F67,0xF35B4B,0xFFD7A8,0xD7D4D5]
    # Two-sided rails, face-out apparel, folded knitwear and headwear on top.
    for sign in [-1,1]:
        var t=Float32(sign)
        for k in range(2):
            if sign>0 and k==0:continue
            var x= -5.814-Float32(k)*3.171
            var z=t*AISLE if sign<0 else Float32(1.379)
            s.put(x,1.693,z,1.48,0.074,0.879,0xE7BA88,1,3)
            for v in [-1,1]:
                var b=Float32(v)
                s.put(x,1.524,z+b*0.27,1.362,0.035,0.036,0xBDBBB5,2)
                s.put(x,1.541,z+b*0.19,0.045,0.055,0.428,BRASS,2)
                for i in range(9):
                    var seed=32+i+31*k+sign*13+v*5
                    var idx=(i//3+7*k+sign+5+3*v)%12
                    var u=Float32(i-4)*0.146
                    if i==8 and v==-sign:idx=9 if sign<0 else 0
                    shirt(s,x+u,1.409,z+b*0.317,colors[idx],-PI/2+0.079*sin(Float32(seed)),seed)
            for i in range(3):
                cap(s,x+0.519,1.733,z+Float32(i)*0.253-0.253,colors[(i+3*k+2)%12],-PI/2)
            for i in range(2):
                for j in range(4):
                    s.put(x-0.226,1.77+Float32(j)*0.067,z+Float32(2*i-1)*0.19,0.452,0.073,0.349,colors[(j+i+4*k)%12],KNIT,3,0.046*sin(Float32(j)))
        # Rental bag shoulders, diagonal straps, shafts and iron heads.
        for i in range(1 if sign<0 else 0):
            var x= -9.072+Float32(i)*1.317
            var z=5.62*t
            s.solid(x,0.52,z,0.402,1.04,0.42,colors[(i+3)%12],8,1)
            for j in range(3):
                s.put(x,0.128+Float32(j)*0.437,z,0.425,0.083,0.445,INK,2,1)
            s.put(x,0.451,z-t*0.165,0.329,0.571,0.201,INK,8,3)
            s.beam(x-0.135,0.865,z-t*0.163,x+0.128,0.347,z-t*0.305,0.056,IVORY,8)
            for j in range(8):
                var a=Float32(j)*2.41
                var h=1.353+rnd(i+j+14)*0.494
                s.beam(x+0.089*cos(a),0.954,z+0.089*sin(a),x+0.207*cos(a),h,z+0.193*sin(a),0.019,0xD1D7D0,2,1)
                s.put(x+0.207*cos(a),h,z+0.193*sin(a),0.166,0.089,0.091,INK if j%3 else 0xB5BCC4,2,3,a,0.1,-0.22)
        for j in range(3):
            var x= -5.22-Float32(j)*3.665
            s.put(x,3.489,2.322*t,1.128,0.068,0.36,0xEEE7D8,OPAL,3)
            s.put(x,3.423,2.322*t,1.041,0.039,0.312,0xFFF1DF,OPAL,3,0,0,0,0.594)
        if sign>0:continue
        for j in range(3):
            var z=t*(2.41+Float32(j)*1.36)
            s.put(-15.015,3.117,z,0.09,0.747,0.649,WALNUT,1)
            s.put(-14.952,3.117,z,0.488,0.628,0.02,IVORY,14,0,-PI/2,0,0,Float32(j+3))
        for j in range(4):
            var z=t*(3.614+Float32(j)*0.676)
            shirt(s,-14.777,2.12,z,colors[(j+4+2*sign)%12],-PI/2,j+4)
            s.put(-14.926,2.225,z,0.332,0.027,0.027,0xC9C2A8,2)
    # Pro desk, club service tools, balls and accessories in slatwall bays.
    s.put(-14.968,3.114,0,2.7,0.53,0.043,FIR,9,6,-PI/2,0,0,2)
    s.put(-15.012,3.121,1.81,0.548,0.548,0.036,IVORY,11,6,-PI/2)
    for row in range(4):
        var y=0.912+Float32(row)*0.407
        s.put(-14.872,y,0,0.423,0.047,5.84,0xA46940,1)
        for j in range(16):
            var z=Float32(j)*0.352-2.634
            if row>=2:
                cap(s,-14.761,y+0.032,z,colors[(j//3+row*3)%12],-PI/2)
            else:
                s.put(-14.753,y+0.151,z,0.193,0.251,0.318,colors[(j//3+row*5)%12],0,3)
                s.put(-14.646,y+0.163,z,0.018,0.069,0.227,IVORY,8)
    for j in [-1,1]:
        var z=Float32(j)*1.578-2.075
        s.put(-12.003,1.222,z,0.158,0.317,0.083,INK,2)
        s.put(-12.003,1.421,z,0.083,0.396,0.642,INK,2,3,0,0,-0.088)
        s.put(-11.861,1.125,z,0.224,0.093,0.142,0x3D4247,2,3)
        s.put(-11.598,0.615,z,0.09,0.636,0.059,0x8A4B26,1)
    for i in range(9):
        var x=Float32(-11.911)
        var z=Float32(i)*0.143-2.503
        s.put(x,1.17,z,0.189,0.198,0.131,colors[(i//3+7)%12],8)
        s.put(x+0.109,1.171,z,0.018,0.054,0.102,IVORY,8)

def lamp(mut s:Site,x:Float32,z:Float32,h:Float32):
    var rail=Float32(5.83)-abs(z)*0.373
    s.put(x,(h+rail)/2,z,0.038,rail-h+0.17,0.038,0x9D8244,2,1)
    s.put(x,rail-0.041,z,0.185,0.075,0.185,BRASS,2,1)
    # Brass-framed frosted glass, square above, tapering to a central finial.
    s.put(x,h-0.061,z,0.902,0.125,0.902,0xFFEDBB,OPAL,0,0,0,0,1.86)
    s.put(x,h-0.288,z,0.927,0.342,0.927,0xFFE5A2,OPAL,9,PI/4)
    for i in [-1,1]:
        var f=Float32(i)*0.462
        s.put(x+f,h-0.044,z,0.043,0.144,0.964,0x655238,2)
        s.put(x,h-0.044,z+f,0.964,0.144,0.043,0x655238,2)
        for j in [-1,1]:
            s.beam(x+f,h-0.12,z+Float32(j)*0.462,x,h-0.459,z,0.027,0x57412E,2)
    s.put(x,h-0.461,z,0.087,0.102,0.087,BRASS,2,2)

def bentwood(mut s:Site,x:Float32,z:Float32,angle:Float32,high:Bool=False):
    var old=s.origin
    var yaw=s.rot
    s.origin=s.pos(x,0,z)
    s.rot+=angle
    var y=Float32(0.758 if high else 0.461)
    s.put(0,y,0,0.446,0.077,0.469,0x36241D if high else WALNUT,POLISH,3)
    for i in [-1,1]:
        var a=Float32(i)
        s.beam(0.212*a,0.017,-0.208,0.174*a,y,-0.166,0.041,0x382119,1)
        s.beam(0.211*a,0.017,0.202,0.203*a,y+0.487,0.237,0.044,0x382119,1)
        s.put(a*0.197,y*0.392,0,0.027,0.036,0.388,0x392116,1)
        s.put(0,y*0.392,a*0.184,0.403,0.034,0.031,0x513628,1)
    for j in range(3):
        var dy=Float32(j)*0.121
        s.put(0,y+0.211+dy,0.229+dy*0.053,0.437,0.069,0.035,0x442C22,POLISH,3)
    s.rot=yaw
    s.origin=old

def setting(mut s:Site,x:Float32,y:Float32,z:Float32):
    # Condiment carrier, salt and pepper, ketchup and folded napkins.
    s.put(x,y+0.032,z,0.235,0.06,0.183,0x5D4332,1,3)
    s.put(x-0.045,y+0.144,z,0.072,0.199,0.072,0xB82D19,0,1)
    s.put(x-0.045,y+0.244,z,0.075,0.071,0.075,0xAB2516,0,4)
    s.put(x-0.045,y+0.279,z,0.042,0.038,0.042,IVORY,0,1)
    for i in [-1,1]:
        var t=Float32(i)
        s.put(x+0.043,y+0.104,z+t*0.045,0.052,0.124,0.052,IVORY if i<0 else 0x4A382B,0,1)
        s.put(x+0.043,y+0.175,z+t*0.045,0.053,0.033,0.053,0xC2BFB2,2,2)
        s.put(x+t*0.093,y+0.021,z+t*0.296,0.242,0.043,0.074,0xFAF2E9,8,3,0.056)
        s.put(x+t*0.103,y+0.025,z+t*0.294,0.041,0.051,0.079,0xE9DDCD,8,3)

def bistro(mut s:Site,x:Float32,z:Float32,w:Float32):
    s.solid(x,0.766,z,w,0.081,0.863,0x985634,POLISH,3)
    var count=2 if w>1.36 else 1
    for k in range(count):
        var u=x+(Float32(k)-Float32(count-1)*0.5)*w/Float32(count)
        s.put(u,0.373,z,0.106,0.74,0.106,INK,2,1)
        s.put(u,0.052,z,0.524,0.071,0.539,INK,2,1)
        for i in [-1,1]:
            bentwood(s,u,z+Float32(i)*0.726,PI if i<0 else Float32(0))
        setting(s,u,0.811,z)
    s.volume(x,0.446,z,w-0.144,0.892,1.729)

def screen(mut s:Site,x:Float32,y:Float32,z:Float32,w:Float32,a:Float32):
    var v=turn(0,0.072,a)
    s.put(x,y,z,w+0.085,w*0.563+0.082,0.116,0x161B1C,2,3,a)
    s.put(x+v.x,y,z+v.z,w,w*0.563,0.018,IVORY,20,6,a,0,0,Float32(Int(x+abs(z))%8))

def jersey(mut s:Site,x:Float32,y:Float32,z:Float32,a:Float32,id:Int):
    var old=s.origin
    var rot=s.rot
    s.origin=s.pos(x,y,z)
    s.rot+=a
    s.put(0,0,0,1.096,1.301,0.077,0x392523,1)
    s.put(0,0,0.049,1.008,1.218,0.037,0xDDD4BA if id%2 else 0x192B39,8)
    s.put(0,0.078,0.095,0.958,0.939,0.041,0x722D43,KNIT,8)
    s.put(0,0.067,0.125,0.345,0.376,0.013,IVORY,9,6,0,0,0,Float32(237+id%5))
    s.put(0,0.38,0.127,0.302,0.085,0.012,IVORY,9,6,0,0,0,251)
    for t in [-1,1]:
        s.put(0,-0.349+0.028*Float32(t),0.122,0.612,0.024,0.011,IVORY,8)
        s.put(0.358*Float32(t),-0.478,0.073,0.163,0.109,0.013,IVORY,14,0,0,0,0,Float32(id+t))
    s.put(0,-0.503,0.077,0.347,0.067,0.018,BRASS,2)
    s.rot=rot;s.origin=old

def bottle(mut s:Site,x:Float32,y:Float32,z:Float32,id:Int):
    var colors:List[Int]=[0x415245,0x9C4C1E,0x433023,0x8C6225,0xABC8B9,0x233E2F,0xCE9A4D,0x586E7D]
    var c=colors[id%8]
    var h=0.144+0.109*rnd(id)
    var d=0.069+0.047*rnd(id+15)
    s.put(x,y+h/2,z,d,h,d,c,2,1)
    s.put(x,y+h,z,d,0.069,d,c,2,2)
    s.put(x,y+h+0.058,z,0.042,0.112,0.042,c,2,1)
    s.put(x,y+h+0.116,z,0.045,0.046,0.045,BRASS if id%3 else 0x993823,2,1)
    s.put(x,y+h*0.505,z,d+0.003,h*0.512,d+0.003,IVORY if id%3 else 0x893B23,0,1)
    s.put(x,y+h*0.539,z,d+0.006,h*0.128,d+0.006,WALNUT if id%3 else BRASS,2,1)

def back_bar(mut s:Site):
    var base=s.origin
    var a=s.rot
    s.origin=s.pos(4.946,0,-7.51)
    s.rot+=PI/2
    bar_case(s)
    # A dark timber back bar with a polished counter and short return.
    for i in range(3):
        var x=Float32(i)*2.398+7.245
        s.put(x,1.746,-5.975,2.311,1.369,0.036,0x98A39B,31)
        s.put(x-1.184,1.767,-5.894,0.094,1.539,0.231,0x422A20,1)
        screen(s,x,2.818,-5.86,1.353,0)
        if i<2:
            s.put(x+1.316,2.865,-5.891,0.938,0.742,0.086,IVORY,14,0,0,0,0,Float32(i+5))
            s.put(x+1.316,2.865,-5.842,0.869,0.678,0.019,IVORY,9,6,0,0,0,Float32(253+i))
    for level in range(3):
        var y=1.11+Float32(level)*0.466
        s.put(9.716,y-0.039,-5.828,7.244,0.071,0.383,0x412820,1)
        s.put(9.716,y,-5.687,7.206,0.016,0.036,0xF8C376,OPAL)
        for i in range(39):
            var u=6.212+Float32(i)*0.182
            if (i//5+level)%5!=3:
                bottle(s,u,y,-5.747+(rnd(i+168)-0.5)*0.112,103*level+i)
    for i in range(7):
        var x=7.341+Float32(i)*0.883
        bentwood(s,x,-3.089,0,True)
        s.put(x,0.532,-3.733,0.794,0.691,0.044,OAK,1,3)
        s.put(x,0.532,-3.696,0.702,0.601,0.046,MAPLE,PANEL)
        if i%2==0:
            s.put(x,TOP+0.088,-3.986,0.084,0.177,0.084,0xBCD8DB,4,1)
            s.put(x,TOP+0.009,-3.984,0.136,0.017,0.136,0xD6B377,0,1)
        s.put(x,0.173,-3.581,0.051,0.056,0.329,BRASS,2)
    s.volume(9.981,0.647,-3.084,5.926,1.297,0.476)
    s.put(9.991,0.19,-3.488,6.24,0.061,0.061,BRASS,2,1,0,0,PI/2)
    for i in range(6):
        var x=7.234+Float32(i)*0.193
        s.put(x,1.317,-4.242,0.047,0.517,0.047,BRASS,2,1)
        s.put(x,1.471,-4.163,0.041,0.193,0.041,BRASS,2,1,0,PI/2)
        s.put(x,1.658,-4.242,0.071,0.271,0.074,FIR if i%2 else 0xA34B32,1,3,0,0.206)
    s.origin=base
    s.rot=a
    # Pass-through counter, stainless work surfaces and the beverage cooler.
    # Two service stations flank the clear route into the cooler and office.
    s.solid(14.59,0.548,0.066,0.872,1.088,1.28,MAPLE,PANEL)
    s.solid(14.59,0.548,3.932,0.872,1.088,1.28,MAPLE,PANEL)
    for z in [Float32(0.066),Float32(3.932)]:
        s.put(14.551,1.134,z,1.033,0.087,1.38,WALNUT,POLISH)
        s.put(15.046,1.889,z,0.069,1.513,1.38,0x434747,2)
        s.put(14.713,2.524,z,0.734,0.347,1.38,0xA3A19B,2,3)
        s.put(14.54,2.323,z,0.114,0.038,1.32,0xFFF2DC,OPAL)
    s.solid(14.693,1.144,-1.797,0.768,2.278,1.275,INK,2,3)
    s.put(14.283,1.096,-1.797,0.068,1.912,1.186,0x70858A,2)
    s.put(14.217,2.151,-1.797,0.103,0.197,1.256,0x86BEE7,OPAL)
    for j in range(5):
        for i in range(7):
            s.put(14.21,0.365+Float32(j)*0.348,-2.289+Float32(i)*0.165,0.113,0.238,0.118,0xAE392B if i%2 else 0x4B798F,2,1)
    s.put(14.13,1.102,-1.797,0.029,1.914,1.213,IVORY,4,6,PI/2)

def grill(mut s:Site):
    back_bar(s)
    for i in range(3):
        var x=3.89+Float32(i)*2.809
        for j in [-1,1]:
            lamp(s,x,Float32(j)*2.205,3.775)
    for j in [-1,1]:
        var t=Float32(j)
        for i in range(6):
            for k in range(2):
                var z=t*(1.14+2.89*Float32(k))
                var h=5.86-abs(z)*0.378
                s.put(3.558+Float32(i)*2.066,h,z,0.168,0.055,0.168,0xFFF2CC,OPAL,1,0,t*0.36)
        s.put(15.048,3.498,t*3.171,0.148,0.127,6.328,0xBB8C5E,1)
        s.put(2.271,3.498,t*3.171,0.148,0.127,6.328,0xBB8C5E,1)
    # Memorabilia on either side of the hall. A long shared table faces the patio.
    jersey(s,2.272,2.719,3.586,-PI/2,0)
    # Two modeled flat panels on the solid wall above the banquette.
    # The Aspen listing gives six screens, but only four mount points are visible.
    for j in range(2):
        var position= -2.854-Float32(j)*2.195
        jersey(s,2.27,2.061,position,-PI/2,2-j)
        s.put(2.285,3.136,position,0.114,0.236,0.488,INK,2)
        screen(s,2.378,3.126,position,1.267,-PI/2)
    s.view(0,40,6.514,1.61,-1.349,-1.041,0.188)
    screen(s,2.305,1.519,3.568,1.224,-PI/2)
    for t in [-1,1]:
        for j in range(3):
            s.put(2.263,1.537+Float32(j)*0.695,3.636+Float32(t)*1.086,0.501,0.516,0.052,IVORY,14,0,-PI/2,0,0,Float32(j+3*t))
    bistro(s,3.963,4.626,1.537)
    bistro(s,6.445,4.626,1.293)
    bistro(s,5.463,1.927,2.93)
    bistro(s,6.692,-4.561,1.609)
    # Burgundy upholstered window bench and service station by the entrance.
    s.solid(2.602,0.247,-4.758,0.717,0.489,2.664,0x672E2A,8,3)
    s.put(2.346,0.912,-4.758,0.196,0.957,2.664,0x6A2A28,8,3,0,0,-0.058)
    s.solid(3.524,0.771,-4.613,0.856,0.079,1.345,0x985634,POLISH,3)
    s.put(3.524,0.381,-4.613,0.139,0.758,0.139,INK,2,1)
    bentwood(s,4.217,-4.621,-PI/2)
    setting(s,3.522,0.814,-4.584)
    s.solid(2.601,0.571,-2.139,0.715,1.141,1.108,MAPLE,PANEL)
    s.put(2.601,1.179,-2.139,0.837,0.097,1.197,WALNUT,POLISH)
    s.put(2.977,0.859,-2.139,0.535,0.243,0.021,FIR,9,6,-PI/2,0,0,249)
    planter(s,2.563,1.232,-2.356,0.291)

def sling(mut s:Site,x:Float32,z:Float32,a:Float32):
    var old=s.origin
    var yaw=s.rot
    s.origin=s.pos(x,0,z)
    s.rot+=a
    var frame=0x49463F
    for j in [-1,1]:
        var v=Float32(j)*0.247
        s.beam(v,0.029,-0.273,v,0.632,-0.145,0.027,frame,2,1)
        s.beam(v,0.029,0.284,v,0.46,0.144,0.029,frame,2,1)
        s.beam(v,0.434,0.132,v,0.931,0.306,0.027,frame,2,1)
        s.beam(v,0.632,-0.144,v,0.621,0.219,0.026,frame,2,1)
        s.beam(v,0.435,-0.19,v,0.435,0.16,0.027,frame,2,1)
    s.put(0,0.448,0,0.486,0.047,0.43,0xB79F80,KNIT,3)
    s.put(0,0.698,0.229,0.473,0.515,0.031,0xBBAB95,KNIT,3,0,0.313)
    s.put(0,0.945,0.311,0.521,0.029,0.029,frame,2,1,0,0,PI/2)
    s.rot=yaw
    s.origin=old

def umbrella(mut s:Site,x:Float32,z:Float32):
    s.put(x,1.384,z,0.042,2.762,0.042,0x40382B,2,1)
    s.put(x,0.082,z,0.616,0.078,0.616,INK,2,1)
    s.put(x,2.491,z,2.519,0.435,2.519,0xC92226,32,10)
    s.put(x,2.749,z,0.127,0.113,0.127,0x79261E,2,1)
    for i in range(8):
        var a=Float32(i)*PI/4
        var dx=cos(a);var dz=sin(a)
        s.beam(x,2.679,z,x+dx*1.253,2.261,z+dz*1.253,0.024,0x602725,2,1)
        s.beam(x,2.182,z,x+dx*0.624,2.469,z+dz*0.624,0.017,0x433C3A,2,1)

def dining_deck(mut s:Site):
    # Warm exposed paving, fine metal supports, woven sling backs and shade.
    s.put(21.431,0.016,0.482,11.297,0.032,8.196,0xC39F8B,33)
    for i in range(3):
        var z=Float32(i-1)*2.629+0.469
        var x=Float32(25.212)
        umbrella(s,x,z)
        s.solid(x,0.808,z,0.919,0.066,0.914,0x393B39,34,3)
        s.put(x,0.427,z,0.081,0.775,0.081,INK,2,1)
        for j in [-1,1]:
            var t=Float32(j)
            sling(s,x,z+0.796*t,PI if j<0 else Float32(0))
            s.beam(x,0.141,z,x+0.356*t,0.052,z,0.046,INK,2)
            s.beam(x,0.141,z,x,0.052,z+0.378*t,0.046,INK,2)
        s.volume(x,0.537,z,0.739,0.97,1.924)
        setting(s,x+0.168,0.845,z)
    for j in [-1,1]:
        var t=Float32(j)
        for i in range(1,2):
            var x=18.49+Float32(i)*3.87
            var z=t*2.582+0.455
            s.solid(x,0.798,z,0.945,0.053,0.94,0x444444,34,3)
            s.put(x,0.416,z,0.103,0.771,0.103,0x403F3A,2,1)
            s.put(x,0.064,z,0.593,0.062,0.581,0x373733,2,1)
            for k in [-1,1]:
                sling(s,x+Float32(k)*0.803,z,-Float32(k)*PI/2)
            s.volume(x,0.477,z,1.924,0.903,0.774)
            setting(s,x,0.829,z)
    for j in range(4):
        var z=Float32(j)*1.889-2.316
        var x=Float32(21.361)
        s.put(x,2.929,z,0.019,0.739,0.019,INK,2,1)
        s.put(x,2.487,z,0.494,0.253,0.494,0x624433,1,2)
        for k in range(3):
            var a=Float32(k)*2.094
            s.beam(x,2.82,z,x+cos(a)*0.193,2.456,z+sin(a)*0.193,0.012,INK,2,1)
        for k in range(24):
            var a=Float32(k)*2.399
            var f=rnd(k+91*j)
            var u=x+cos(a)*0.232
            var v=z+sin(a)*0.232
            s.put(u,2.524-f*f*0.282,v,0.126,0.237,0.172,0x516136 if k%2 else 0x698046,8,2,-a,0.391)
            if k%3!=0:
                s.put(u+0.084*cos(a),2.571-f*f*0.253,v+0.084*sin(a),0.131,0.111,0.128,0xC0135A if k%2 else 0xF1859B,8,2,a)

def service_details(mut s:Site):
    shared_plate(s,8.825,TOP,0.968)
    shared_plate(s,5.378,0.814,1.923)
    shared_plate(s,22.458,0.829,2.762)
    # A serving hatch and paraphernalia from the public bar-side views.
    for i in range(2):
        var z= -0.108+Float32(i)*3.866
        s.put(14.452,1.447,z,0.589,0.517,0.547,0x343231,2,3)
        s.put(14.164,1.712,z,0.087,0.425,0.627,INK,2,3,0,0,0.194)
        s.put(14.115,1.715,z,0.046,0.364,0.545,0x4C6263,2,3,0,0,0.194)
        s.put(14.288,1.222,z+0.522,0.304,0.079,0.41,0xE9D7B7,8)
        for j in range(2):
            s.put(14.744,2.708,z+Float32(j)*0.402,0.34,0.377,0.34,0x825538,1,1)
            s.put(14.744,2.952,z+Float32(j)*0.402,0.588,0.702,0.04,IVORY,10,6,0,0,0,4)
    s.put(11.069,3.959,1.277,2.413,0.588,0.031,IVORY,9,6,PI/2,0,0,252)
    s.put(14.86,2.956,2.127,0.318,0.049,4.04,0xB4AB99,2)
    # Desk-side slatwall displays. Leave the till clear for staff and visitors.
    for j in [-1]:
        var t=Float32(j)
        for i in range(1):
            var x= -9.158+Float32(i)*1.366
            s.put(x,1.97,t*6.004,1.355,2.012,0.087,0xEFBE88,SLATS)
            for k in range(2):
                var h=1.317+Float32(k)*0.736
                s.put(x,h,t*5.84,1.354,0.057,0.32,MAPLE,1)
                for g in range(6):
                    var dx=x+Float32(g)*0.207-0.505
                    var palette:List[Int]=[0x273143,0xEFAC39,0x386D73,0xD75031,0xF3E7CF]
                    s.put(dx,h+0.226,t*5.769,0.176,0.355,0.117,palette[(i+g//2+j+2*k+6)%5],8,3)
                    s.put(dx,h+0.197,t*5.702,0.126,0.056,0.011,IVORY,0)
            s.put(x,2.779,t*5.936,1.007,0.198,0.05,FIR,9,6,Float32(PI if j>0 else 0),0,0,Float32(242+i))
    for i in range(5):
        var z=Float32(i)*0.285-0.661
        var h=1.789+rnd(i+201)*0.208
        s.put(-14.207,h/2,z-4.298,0.022,h,0.021,0xCCC7B6,2,1)
        s.put(-14.209,h,z-4.302,0.041,0.241,0.039,0x3A4659,8,1)
    s.put(-14.206,0.417,-4.311,0.411,0.812,1.543,0x7A4F2B,1,3)

def shared_plate(mut s:Site,x:Float32,y:Float32,z:Float32):
    # A wing plate and a shallow bowl of dip, from the grill's public food gallery.
    s.put(x,y+0.022,z,0.329,0.039,0.324,0xEFE4D1,0,1)
    s.put(x,y+0.041,z,0.349,0.046,0.349,IVORY,0,5)
    for i in range(7):
        var a=Float32(i)*0.822
        var u=x+0.094*cos(a);var v=z+0.098*sin(a)
        var c=0xC05526 if i%3 else 0x9F4823
        s.put(u,y+0.069,v,0.092,0.052,0.067,c,35,2,a,-0.163,a*0.063)
        s.put(u-0.042*cos(a),y+0.064,v-0.041*sin(a),0.061,0.042,0.041,c,35,2,a)
    s.put(x,y+0.077,z,0.075,0.067,0.075,0x312F2C,0,1)
    s.put(x,y+0.112,z,0.069,0.009,0.069,0xE9DBB0,0,1)
    s.put(x-0.246,y+0.105,z,0.081,0.204,0.081,0xCA781B,2,1)
    s.put(x-0.246,y+0.211,z,0.084,0.029,0.084,IVORY,8,1)
