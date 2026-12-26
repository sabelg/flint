"""Furnishings authored in a local room frame. +Z runs from entry to balcony."""
from std.math import abs
from std.math import sin,cos
from flint.core.math import Vec3
from atelier import coffee, vessel, book, reading_light, bedside_clock, indoor_tree, cushion_pair
from sleeping import shaped_back, nightstand
from hearth import firebox, chimney
from cabinetry import base_run, cupboard, high_run, canopy, selection, washstand, looking_glass
from accessories import barista, amenities, plumbing
from collection import atelier
from kit import Set, PI, rnd, swatch, WALNUT, LINEN, PLASTER, TRIM, CHAR, BRONZE, INK, BONE, EBONY, OAK, RUST, JADE

def warm(mut s:Set,x:Float32,y:Float32,z:Float32,p:Float32):
    s.light(x,y,z,p,p*0.595,p*0.282)

def spot(mut s:Set,x:Float32,z:Float32,p:Float32=1.8):
    s.put(x,2.974,z,0.171,0.04,0.171,TRIM,2,2)
    s.put(x,2.948,z,0.128,0.012,0.128,0xFFDFAC,4,2)
    warm(s,x,2.64,z,p)

def pendant(mut s:Set,x:Float32,z:Float32,r:Float32=0.43):
    var brief=atelier(s.theme,s.edition)
    if s.theme>=0 and (brief.luminaire==3 or brief.luminaire==5):
        # Fixture above the breakfast bar. Counter-rotated stems share a
        # shallow ring canopy, with hand blown opal shades clear of the head.
        s.put(x,2.966,z,0.238,0.067,0.238,s.finish.metal,2,2)
        s.put(x,2.655,z,0.021,0.603,0.021,s.finish.metal,2,2)
        s.put(x,2.369,z,0.085,0.189,0.085,s.finish.metal,2,2)
        for k in range(4):
            var angle=Float32(k)*PI*0.5+0.279
            var u=x+cos(angle)*r*0.61
            var v=z+sin(angle)*r*0.61
            var y=2.331+Float32(k%2)*0.112
            s.rod(Vec3(x,y,z),Vec3(u,y,v),0.017,s.finish.metal)
            s.put(u,y-0.041,v,0.051,0.091,0.051,s.finish.metal,2,2)
            s.put(u,y-0.153,v,0.162,0.163,0.162,0xFFE3BA,4,3)
        warm(s,x,2.043,z,1.933)
        return
    if s.edition==1 or s.edition==7 or s.edition==5:
        var width=r*1.771
        s.put(x,2.971,z,width,0.047,0.154,s.finish.wood,1,1)
        for j in range(3):
            var u=x+Float32(j-1)*width*0.427
            var h=Float32(2.183)+0.151*Float32((s.theme+j)%3)
            s.put(u,(h+3)/2,z,0.012,3-h,0.012,CHAR,2,10)
            s.put(u,h+0.109,z,0.064,0.137,0.064,s.finish.metal,2,2)
            s.put(u,h,z,0.211,0.221,0.211,0xFFE7BE,4,3)
        warm(s,x,2.016,z,2.408)
        return
    if s.edition==2 or s.edition==3 or s.edition==6:
        s.put(x,2.712,z,0.017,0.576,0.017,CHAR,2,2)
        s.put(x,2.29,z,r*1.43,0.337,r*1.43,0xFFE8CA,4,19)
        for j in range(5):
            s.put(x,2.13+Float32(j)*0.08,z,r*1.46,0.013,r*1.46,s.finish.wood,1,6)
        warm(s,x,2.042,z,1.932)
        return
    s.put(x,2.64,z,0.019,0.72,0.019,CHAR,2,2)
    s.put(x,2.28,z,r,0.22,r,0xBF8946,2,4)
    s.put(x,2.167,z,r*0.91,0.022,r*0.91,0xFFDFAD,4,2)
    warm(s,x,2.02,z,2.5)

def art(mut s:Set,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,k:Int,side:Float32=0):
    var a=PI*side*0.5
    var u=sin(a);var v=cos(a)
    s.put(x,y,z,w+0.12,h+0.12,0.062,EBONY,1,0,a)
    s.put(x+u*0.031,y,z+v*0.031,w+0.063,h+0.063,0.014,LINEN,0,0,a)
    s.put(x+u*0.043,y,z+v*0.043,w,h,0.009,LINEN,8,0,a,0,0,Float32(k%9))

def plant(mut s:Set,x:Float32,z:Float32,scale:Float32=1):
    var seed=s.theme*10+s.edition
    if s.theme>=0 and (seed%3==0 or s.edition==9) and scale>0.79:
        indoor_tree(s,x,z,scale,seed)
        return
    var pot=0x50443B if s.theme<0 or seed%3==1 else 0xA7AA98
    s.solid(x,0.254*scale,z,0.46*scale,0.51*scale,0.46*scale,pot,3 if pot==0x50443B else 40,5)
    s.put(x,0.504*scale,z,0.468*scale,0.038*scale,0.468*scale,pot,40,6)
    s.put(x,0.519*scale,z,0.413*scale,0.018*scale,0.413*scale,0x3D2A1D,1,2)
    for j in range(24):
        var a=Float32(j)*2.4+Float32(seed)*0.173
        var r=(0.127+0.27*rnd(j+seed))*scale
        var y=(0.79+rnd(j+100)*0.61)*scale
        s.rod(Vec3(x,0.48*scale,z),Vec3(x+sin(a)*r,y,z+cos(a)*r),0.012*scale,0x53603A,0)
        s.put(x+sin(a)*r,y,z+cos(a)*r,0.174*scale,(0.384+0.192*rnd(j+431))*scale,0.143*scale,0x365337 if j%2 else 0x628045,26,26,a,0.7+rnd(j+7)*1.3)

def table(mut s:Set,x:Float32,z:Float32,r:Float32,h:Float32):
    if s.theme>=0 and (s.edition==1 or s.edition==3 or s.edition==6 or s.edition==8):
        var top=s.finish.top if s.edition==3 or s.edition==6 else s.finish.wood
        s.solid(x,h-0.035,z,r,0.07,r,top,28 if s.edition==3 or s.edition==6 else 1,1)
        s.put(x,h-0.083,z,r*0.941,0.029,r*0.941,s.finish.metal,2,1)
        for i in [-1,1]:
            var u=x+Float32(i)*r*0.354
            if s.edition==3 or s.edition==8:
                s.put(u,(h-0.073)/2,z,0.087,h-0.073,r*0.721,s.finish.wood,19,1)
            else:
                for j in [-1,1]:
                    s.put(u,(h-0.073)/2,z+Float32(j)*r*0.364,0.049,h-0.073,0.049,s.finish.metal,2,2)
                s.put(u,0.022,z,0.049,0.044,r*0.764,s.finish.metal,2,1)
    else:
        var top=(s.finish.top if h<0.6 else s.finish.wood) if s.theme>=0 else (0xD2C2AB if h<0.6 else 0x8C573B)
        s.solid(x,h-0.029,z,r,0.058,r,top,28 if h<0.6 else 1,19)
        s.put(x,h-0.065,z,r*0.976,0.017,r*0.976,0xAA7B42,2,19)
        s.put(x,h-0.085,z,r*0.928,0.034,r*0.928,0x5A3826,1,19)
        s.put(x,h*0.5,z,r*0.447,h-0.06,r*0.447,WALNUT,19,19)
        s.put(x,0.036,z,r*0.563,0.065,r*0.563,0x453631,2,19)
        s.put(x,0.063,z,r*0.51,0.024,r*0.51,BRONZE,2,19)
    var seed=Int(x*79+z*29+s.offset.x*53+s.offset.y*21)
    if h>0.67:
        for j in [-1,1]:
            var a=Float32(j)
            var u=x+r*a*0.291
            s.put(u,h+0.009,z,0.319,0.011,0.368,0xB6A18A,5,1,a*0.061)
            s.put(u,h+0.032,z,0.243,0.041,0.243,LINEN,0,5)
            s.put(u,h+0.052,z,0.193,0.009,0.193,0xDECDB1,0,2)
            s.put(u,h+0.027,z+0.161*a,0.193,0.014,0.021,BRONZE,2,1)
            s.put(x+a*0.158,h+0.064,z-a*0.224,0.112,0.126,0.112,0xC3A77D,40,36)
            s.put(x+a*0.158,h+0.114,z-a*0.224,0.097,0.006,0.097,0x573721,40,2)
            s.put(x+a*0.222,h+0.065,z-a*0.224,0.076,0.014,0.074,0xC3A77D,40,12,0,PI/2)
        vessel(s,x,h,z,0.84,abs(seed))
        return
    if s.theme>=0:
        coffee(s,x,h,z,r)
        return
    s.put(x+0.1,h+0.006,z,0.29,0.012,0.2,EBONY,0,1,0.31)
    s.put(x+0.1,h+0.024,z,0.284,0.026,0.193,0xEDE0C8,5,1,0.31)
    s.put(x+0.1,h+0.038,z,0.29,0.008,0.2,EBONY,0,1,0.31)
    s.put(x+0.1,h+0.052,z,0.26,0.024,0.18,BONE,5,1,-0.08)
    s.put(x-0.18,h+0.08,z+0.08,0.12,0.16,0.12,0xCA9864,2,2)
    s.put(x-0.18,h+0.16,z+0.08,0.09,0.012,0.09,0xFFD587,4,2)
    s.put(x-0.18,h+0.185,z+0.08,0.023,0.055,0.024,0xFFC675,4,3)
    s.put(x+0.102,h+0.069,z,0.274,0.012,0.192,0x354849,1,1,-0.08)
    s.put(x+0.103,h+0.076,z,0.168,0.115,0.004,0xBC9262,8,0,-0.08,-PI/2,0,4)
    s.put(x-0.18,h+0.155,z+0.08,0.122,0.021,0.122,BRONZE,2,6)
    s.put(x-0.18,h+0.165,z+0.08,0.108,0.006,0.108,0xE0C295,40,2)
    if r>0.834:
        var u=x-r*0.102
        var v=z-r*0.203
        s.put(u,h+0.122,v,0.177,0.243,0.177,0x56716D if seed%2 else 0xB6A18B,28,20)
        for i in range(11):
            var a=Float32(i)*2.4
            var radius=0.049+0.117*rnd(seed+i+871)
            var q=Vec3(u+radius*sin(a),h+0.445+0.112*rnd(seed+i)-0.599*radius,v+radius*cos(a))
            s.rod(Vec3(u,h+0.211,v),q,0.005,0x465D37,1)
            s.put(q.x+0.037*sin(a),q.y-0.057,q.z+0.037*cos(a),0.065,0.144,0.063,0x44603D,26,26,a,0.896)
            var tint=0xF5ECE2 if i%3==0 else 0xCE8765 if seed%2 else 0xE0B17E
            s.put(q.x,q.y+0.011,q.z,0.091,0.098,0.09,tint,43,27,a,0.276*sin(a),0.264*cos(a))

def chair(mut s:Set,x:Float32,z:Float32,a:Float32,c:Int):
    s.block(x,z,0.48,0.46)
    cushion_pair(s,x,0.46,z,0.54,0.14,0.53,c,a)
    cushion_pair(s,x-0.205*sin(a),0.76,z-0.205*cos(a),0.55,0.122,0.57,c,a,PI/2-0.15)
    s.put(x,0.388,z,0.467,0.047,0.462,s.finish.wood,1,1,a)
    for u in [-1,1]:
        for v in [-1,1]:
            var dx=0.193*Float32(u);var dz=0.184*Float32(v)
            s.put(x+dx*cos(a)+dz*sin(a),0.215,z+dz*cos(a)-dx*sin(a),0.04,0.43,0.04,EBONY,1,10)

def sofa(mut s:Set,x:Float32,z:Float32,a:Float32,c:Int,accent:Int):
    var sn=sin(a);var cs=cos(a)
    var design=atelier(s.theme,s.edition).lounge if s.theme>=0 else 0
    s.block(x,z,0.93+1.27*abs(cs),0.93+1.27*abs(sn))
    s.put(x,0.2,z,2.21,0.28,0.95,c,35,7,a)
    s.put(x+sn*0.469,0.283,z+cs*0.469,2.091,0.009,0.014,c,5,1,a)
    s.put(x,0.099,z,2.093,0.069,0.841,0x64442E,1,1,a)
    s.put(x-sn*0.38,0.61,z-cs*0.38,2.17,0.76,0.235,c,5,7,a,-0.09)
    if design==3:
        # A continuous seat with twelve vertical back channels and a low wood rail.
        cushion_pair(s,x+sn*0.084,0.434,z+cs*0.084,1.849,0.218,0.784,c,a)
        s.put(x+sn*0.466,0.145,z+cs*0.466,2.186,0.121,0.038,s.finish.wood,1,1,a)
        for j in range(12):
            var shift=(Float32(j)-5.5)*0.154
            s.put(x+cs*shift-sn*0.227,0.756,z-sn*shift-cs*0.227,0.156,0.567,0.217,c,35,7,a,-0.151)
    elif design==4:
        # Triple box cushions in a wide timber frame.
        for j in [-1,0,1]:
            var shift=Float32(j)*0.613
            var u=x+cs*shift;var v=z-sn*shift
            cushion_pair(s,u+sn*0.083,0.434,v+cs*0.083,0.609,0.222,0.776,c,a)
            cushion_pair(s,u-sn*0.24,0.746,v-cs*0.24,0.622,0.227,0.588,c,a,PI/2-0.132,-0.026*shift)
    for j in [-1,1]:
        var t=Float32(j)
        var u=x+cs*t*0.461;var v=z-sn*t*0.461
        if design!=3 and design!=4:
            cushion_pair(s,u+sn*0.08,0.435,v+cs*0.08,0.92,0.207,0.775,c,a)
            cushion_pair(s,u-sn*0.247,0.752,v-cs*0.247,0.938,0.246,0.597,c,a,PI/2-0.16+0.026*t,0.031*t)
        s.put(x+cs*t,0.736,z-sn*t,0.216,0.088,0.942,c,35,7,a)
        for side in [-1,1]:
            var e=Float32(side)
            s.put(x+cs*t*0.94+sn*e*0.382,0.058,z-sn*t*0.94+cs*e*0.382,0.092,0.116,0.092,EBONY,1,10,a)
        if design==4 or design==5:
            s.put(x+cs*t,0.493,z-sn*t,0.205,0.449,0.936,s.finish.wood,19,1,a)
            s.put(x+cs*t+sn*0.47,0.711,z-sn*t+cs*0.47,0.198,0.018,0.017,s.finish.metal,2,1,a)
        else:
            s.put(x+cs*t,0.503,z-sn*t,0.212,0.473,0.939,c,35,7,a)
        var scale=Float32(0.483 if design==3 or (design==5 and j==-1) else 0.539)
        s.put(u+cs*t*0.205,0.534+scale*0.431,v-sn*t*0.205,scale,scale,0.231,accent if j==1 else BONE,22,21,a+t*0.34,-0.25,t*0.18)
    if design==5:
        s.put(x+sn*0.089,0.733,z+cs*0.089,0.586,0.446,0.214,s.finish.paint,35,21,a+0.155,-0.161,0.106)

def bed(mut s:Set,x:Float32,z:Float32,c:Int,wood:Int,a:Float32=-1):
    var seed=Int(abs(s.offset.x*61+s.offset.y*337+z*19+x*23))
    var brief=atelier(s.theme,s.edition)
    # Keep the owner's finishes across a family apartment. Give each bedroom
    # a different furniture suite, light fitting, pillow grouping and wall print.
    var suite=s.rooms[len(s.rooms)-1].x
    var room=0
    var cursor=len(s.beds)-1
    while cursor>=0 and s.beds[cursor].y==suite:
        room+=1
        cursor-=2
    if room>0:
        brief.luminaire=(brief.luminaire+5*room)%6
        brief.bedding=(brief.bedding+2*room)%5
    var schedule=(selection(s,29,34)+31*room)%100
    var design=schedule//10 if s.theme>=0 else seed%4
    # Save centre, orientation and owning suite for the camera solver.
    s.beds.append(s.pt(x,0,z))
    s.beds.append(Vec3(a,suite,0))
    # Headboard against a side wall.
    s.solid(x,0.225,z,2.13,0.39,1.88,wood,1,1)
    if design==0:
        # Loose rows of buttons inset into a channelled upholstered field.
        s.put(x-0.999*a,0.829,z,0.139,1.536,2.264,wood,1,1)
        s.put(x-a*0.905,1.152,z,0.163,0.873,2.208,0x956549,5,7)
        for k in range(7):
            s.put(x-a*0.823,1.458,z+Float32(k-3)*0.292,0.026,0.035,0.035,0x6E4936,5,3)
        for k in [-1,1]:
            s.put(x-a*0.918,1.131,z+Float32(k)*1.108,0.153,0.93,0.037,s.finish.metal,2,1)
    elif design==4:
        # Three saddle-backed panels, a broad walnut keyline and chrome foot caps.
        s.put(x-a*0.997,0.819,z,0.129,1.569,2.286,wood,1,1)
        for j in range(3):
            var u=z+Float32(j-1)*0.733
            s.put(x-a*0.901,1.098,u,0.145,0.887,0.719,s.finish.paint,35,7)
            s.put(x-a*0.892,1.554,u,0.106,0.023,0.69,s.finish.metal,2,1)
    elif design==5:
        # Mid-century wall of individually spaced, oil-rubbed timber battens.
        s.put(x-a*1.002,0.798,z,0.121,1.511,2.245,EBONY,1,1)
        for j in range(22):
            var u=z+(Float32(j)-10.5)*0.101
            s.put(x-a*0.931,1.138,u,0.101,0.779,0.089,wood,19,1)
        for i in [-1,1]:
            s.put(x-a*0.873,1.044,z+Float32(i)*0.508,0.119,0.663,1.005,s.finish.sofa,35,7)
        s.put(x-a*0.951,1.568,z,0.214,0.052,2.282,s.finish.wood,1,1)
    elif design==3:
        s.put(x-a*0.99,0.796,z,0.16,1.434,2.251,wood,19,1)
        s.put(x-a*0.89,0.945,z,0.12,0.913,2.108,0x77513F,5,7)
        for j in range(9):
            s.put(x-a*0.818,1.185,z+Float32(j-4)*0.232,0.074,0.578,0.229,0x96614A,5,7)
    else:
        shaped_back(s,x,z,a,design)
    s.put(x+a*0.025,0.043,z,1.996,0.084,1.764,EBONY,1,1)
    s.put(x,0.48,z,2.1,0.25,1.86,0xDDCEB5,5,7)
    s.put(x+0.158*a,0.616,z,1.846,0.241,1.945,0xF4EFE7,5,7)
    var flip=Float32(PI if a<0 else 0)
    s.put(x+0.136*a,0.621,z,1.987,0.455,2.118,0xFDFBF6,38,15,flip)
    var trim=0xA06546 if seed%4==0 else 0x345059 if seed%4==1 else 0x6A6652 if seed%4==2 else 0x9A806B
    if s.theme>=0:
        trim=s.finish.accent if s.edition%3!=1 else s.finish.paint
        if room==1:
            trim=s.finish.sofa
        elif room==2:
            trim=s.finish.curtain
        elif room==3:
            trim=s.finish.paint if s.edition%3!=1 else s.finish.accent
    s.put(x+0.568*a,0.621,z,0.62,0.455,2.118,trim,39,22,flip,0,0,Float32(1+s.finish.rug if s.theme>=0 and s.edition%3==1 else 0))
    # The turned-down sheet rides over the duvet, tucks under both edges
    # and follows the bed when the suite is handed.
    s.put(x-0.271*a,0.804,z,0.441,0.26,2.121,0xFCF8F1,38,37,flip)
    # A pair of Euro shams behind folded linen sleeping pillows.
    for i in [-1,1]:
        var t=Float32(i)
        var angle=a*PI/2+0.069*t
        s.put(x-a*0.682,1.088,z+t*0.465,0.974,0.648,0.274,0xFEFCF5,38,21,angle,-0.18,0.078*t)
        s.put(x-a*0.473,1.021+0.018*t,z+t*0.476,0.961,0.517,0.306,0xFFFCF3,38,21,angle+0.05,-0.352,-0.045*t)
        if brief.bedding==1 or brief.bedding==4:
            s.put(x-a*0.279,0.969,z+t*0.323,0.48,0.416,0.229,trim,22,21,angle+t*0.145,-0.24,0.171*t)
    if brief.bedding==0:
        s.put(x-0.254*a,0.942,z,0.802,0.299,0.201,trim,22,21,a*PI/2-0.04,-0.29,0.039)
    elif brief.bedding==2 or brief.bedding==3:
        if brief.bedding==3:
            s.put(x-a*0.234,0.983,z-0.161,0.554,0.427,0.239,s.finish.paint,22,21,a*PI/2-0.109,-0.221,0.133)
            s.put(x-a*0.198,0.97,z+0.233,0.456,0.401,0.226,BONE,22,21,a*PI/2+0.13,-0.244,-0.159)
        s.put(x-a*Float32(0.026 if brief.bedding==3 else 0.216),0.923,z,0.906,0.231,0.221,trim,22,29,a*PI/2+0.024,0,0.009)
    elif brief.bedding==4:
        s.put(x-a*0.08,0.92,z,0.553,0.321,0.212,LINEN,35,21,a*PI/2,-0.284,0.014)
    for i in [-1,1]:
        var t=Float32(i)
        var u=x-0.694*a;var v=z+t*1.295
        nightstand(s,u,v,a,schedule%10)
        if brief.luminaire==4:
            s.put(u,2.322,v,0.017,1.356,0.017,CHAR,2,2)
            s.put(u,1.747,v,0.108,0.218,0.108,BRONZE,2,2)
            s.put(u,1.528,v,0.284,0.284,0.284,0xFFE7BC,4,3)
            warm(s,u,1.484,v,0.852)
        elif brief.luminaire==0:
            s.put(x-a*1.032,1.391,v,0.076,0.537,0.149,0x40352B,2,1)
            s.put(x-a*0.913,1.344,v,0.201,0.023,0.031,BRONZE,2,1)
            s.put(x-a*0.818,1.416,v,0.037,0.155,0.037,BRONZE,2,2)
            s.put(x-a*0.818,1.587,v,0.19,0.306,0.19,0xFFE6C1,4,19)
            for k in [-1,1]:
                s.put(x-a*0.818,1.587+Float32(k)*0.148,v,0.196,0.014,0.196,BRONZE,2,19)
            warm(s,x-a*0.711,1.549,v,0.719)
        elif brief.luminaire==2 or brief.luminaire==3 or brief.luminaire==5:
            reading_light(s,u,v,a,t,brief.luminaire)
            warm(s,u+a*0.053,1.153,v-t*0.063,0.69 if brief.luminaire==3 else Float32(0.781))
        else:
            s.put(u,0.772,v,0.226,0.344,0.224,0x8F7256 if design==3 else 0x687A79,40,20)
            s.put(u,0.95,v,0.048,0.209,0.048,BRONZE,2,2)
            s.put(u,0.941,v,0.394,0.018,0.394,0x987443,2,6)
            s.put(u,1.288,v,0.281,0.016,0.281,BRONZE,2,6)
            s.put(u,1.115,v,0.392,0.352,0.392,0xFFDAA7,4,4)
            s.put(u,0.587,v,0.235,0.037,0.235,EBONY,1,2)
            s.put(u,1.299,v,0.071,0.028,0.071,BRONZE,2,2)
            warm(s,u,1.12,v,0.76)
        if i==1 or brief.luminaire==1 or brief.luminaire==3:
            book(s,u+a*0.179,0.579,v+0.051*t,0.757,a*PI/2-0.128,0x435B5A,seed)
            if i==1:
                book(s,u+a*0.181,0.608,v+0.045*t,0.681,a*PI/2+0.045,s.finish.wood,seed+2)
        else:
            vessel(s,u+a*0.123,0.578,v+0.118*t,0.782,seed)
            if brief.luminaire==0 or brief.luminaire==4 or brief.luminaire==5:
                bedside_clock(s,u+0.151*a,0.578,v-0.087*t,a)
    # Choose a print size and mounting style for each suite.
    var artwork=0 if seed%4==0 else 4 if seed%4==1 else 1 if seed%4==2 else 3
    if room>0:
        artwork=(room*3+Int(suite)+s.edition)%9
    if room==0 and s.edition==3 and (s.theme==2 or s.theme==5 or s.theme==9):
        # Individual walnut marquetry. The end grain follows a cut skyline over
        # the headboard with a contrasting inset disc of hammered brass.
        var mount=x-a*1.032
        s.put(mount,2.183,z,0.061,0.87,1.971,EBONY,1,1)
        s.put(mount+0.034*a,2.183,z,0.011,0.796,1.896,s.finish.top,28)
        s.put(mount+0.049*a,2.373,z-0.511,0.231,0.011,0.231,BRONZE,2,19,0,0,PI/2)
        for k in range(31):
            var t=Float32(k)/30
            var v=z+(t-0.5)*1.821
            var peak=0.191+0.311*(1-abs(t*2-1))+0.068*sin(21*t+Float32(s.theme))+0.046*rnd(k+seed)
            var lower=0.106+0.131*(1-t)+0.069*sin(12*t+1)
            s.put(mount+a*0.057,1.789+peak/2,v,0.02,peak,0.061,wood,1)
            s.put(mount+a*0.071,1.789+lower/2,v,0.021,lower,0.061,s.finish.paint,1)
    elif design==2:
        for k in [-1,1]:
            art(s,x-a*1.033,2.214,z+Float32(k)*0.492,0.744,0.844,1 if k<0 else 6,a)
    else:
        art(s,x-a*1.033,2.156,z,Float32(0.827 if artwork==0 else 1.614),0.886,artwork,a)
    for j in [-1,1]:
        var side=Float32(j)
        s.put(x-a*1.044,0.909,z+side*1.498,0.028,0.144,0.085,0xD4C7B2,0,1)
        s.put(x-a*1.027,0.921,z+side*1.498,0.011,0.078,0.052,LINEN,0,1)

def fire(mut s:Set,x:Float32,z:Float32,a:Float32,wide:Float32=1.52):
    var style=selection(s,53,42)//10
    var h=firebox(s,x,z,a,wide)
    chimney(s,x,z,a,wide,h,style)
    var seed=Int(abs(s.offset.x*3.37+z*17+s.offset.y*4))
    var front=x+a*Float32(0.282 if style==2 or style==4 or style==8 else 0.244)
    if style==6 or style==9:
        for j in [-1,1]:
            art(s,front,2.012,z+Float32(j)*wide*0.207,wide*0.331-0.044,0.88 if style==6 else Float32(0.589),seed+3*j+9,a)
    elif style!=3 and style!=7:
        var span=wide*Float32(0.492 if style==4 else 0.689 if style==0 or style==5 else 0.767)
        art(s,front,2.026,z,span,Float32(0.95 if style==4 else 0.781),seed+style,a)
    warm(s,x+a*0.544,0.696,z,1.67)

def crockery(mut s:Set,x:Float32,h:Float32,z:Float32,j:Int):
    var porcelain=0xF4EEE5 if j%3!=0 else 0xBBCCC8
    for k in range(4):
        s.put(x,h+0.018+Float32(k)*0.023,z,0.245,0.035,0.245,porcelain,40,23)
    for k in range(3):
        var t=z+0.223+Float32(k)*0.132
        s.put(x,h+0.054,t,0.093,0.107,0.093,0xF6F3EB,40,36)
        s.put(x+0.053,h+0.061,t,0.076,0.014,0.074,0xFAF4EE,40,12,0,PI/2)

def kettle(mut s:Set,x:Float32,z:Float32):
    var satin=0xB5AB98
    s.put(x,1.015,z,0.195,0.031,0.195,CHAR,2,2)
    s.put(x,1.083,z,0.218,0.176,0.218,satin,41,3)
    s.put(x,1.146,z,0.149,0.016,0.149,0xACA497,41,19)
    s.put(x,1.162,z,0.045,0.036,0.045,INK,2,3)
    s.put(x,1.193,z,0.201,0.106,0.018,INK,2,25,PI/2)
    for k in [-1,1]:
        s.put(x,1.143,z+Float32(k)*0.09,0.018,0.094,0.019,INK,2,10)
    s.rod(Vec3(x+0.065,1.071,z+0.024),Vec3(x+0.149,1.151,z+0.066),0.046,satin,41)
    s.put(x+0.155,1.153,z+0.068,0.042,0.033,0.054,CHAR,2,3)

def kitchen(mut s:Set,x:Float32,z:Float32,wood:Int):
    var steel=0xB8B4AD
    var seed=Int(abs(s.offset.x*17+s.offset.y*53+s.offset.z*11))
    var brass=BRONZE if seed%3==0 else 0x584838 if seed%3==1 else 0xAFA89F
    var finish=0x886147 if seed%2==0 else wood
    var stone=0x514F4D if seed%3==1 else 0xDAD4C8
    if s.theme>=0:
        finish=s.finish.paint if s.edition%3!=0 else wood
        stone=s.finish.top
        brass=s.finish.metal
    s.solid(x,0.456,z,0.72,0.912,2.91,finish,1)
    s.put(x+0.364,0.055,z,0.012,0.107,2.91,0x2B231E,1)
    # Four quartz cuts leave a real recess for the stainless steel sink.
    var basin=z+0.818
    s.put(x,0.946,z-0.481,0.79,0.068,2.018,stone,28)
    s.put(x,0.946,z+1.299,0.79,0.068,0.382,stone,28)
    for k in [-1,1]:
        s.put(x+Float32(k)*0.301,0.946,basin,0.188,0.068,0.584,stone,28)
    s.put(x,0.917,basin,0.422,0.009,0.591,0x706D69,41,1)
    s.put(x,0.924,basin,0.087,0.012,0.087,INK,2,2)
    s.put(x,0.93,basin,0.072,0.017,0.072,steel,41,6)
    for k in [-1,1]:
        s.put(x+Float32(k)*0.202,0.951,basin,0.016,0.066,0.584,steel,41,1)
        s.put(x,0.951,basin+Float32(k)*0.286,0.415,0.066,0.015,steel,41,1)
    s.put(x-0.267,1.111,basin,0.04,0.258,0.04,brass,41,19)
    s.put(x-0.147,1.299,basin,0.269,0.135,0.032,brass,41,25)
    s.put(x-0.027,1.204,basin,0.043,0.086,0.043,brass,41,19)
    s.put(x-0.267,1.008,basin,0.066,0.056,0.066,brass,2,2)
    s.put(x-0.256,1.096,basin-0.046,0.041,0.038,0.102,brass,2,1)
    s.put(x-0.248,1.148,basin-0.091,0.022,0.134,0.021,brass,2,10,0,0,-0.326)
    # Tile returns, recessed panel doors and a continuous toe kick.
    s.put(x-0.337,1.981,z,0.053,2.006,2.956,0xF6F5EF,12)
    base_run(s,x,z,finish,brass)
    for k in [-1,1]:
        var t=Float32(k)
        var mid=z+t*0.963
        var bank=high_run(s,k)
        if bank==0:
            for tier in range(3):
                var h=1.633+Float32(tier)*0.431
                s.put(x-0.12,h,mid,0.386,0.049,1.022,finish,1,1)
                s.put(x+0.034,h-0.028,mid,0.029,0.009,0.968,0xFFDEB4,4)
                if tier==0:
                    crockery(s,x-0.092,h+0.025,mid-0.279,seed)
                elif tier==1:
                    for stack in range(2):
                        for m in range(3):
                            s.put(x-0.113,h+0.074+Float32(m)*0.033,mid+Float32(stack)*0.341-0.255,0.238,0.099,0.238,0xEDE8DC,40,23)
                    s.put(x-0.102,h+0.144,mid+0.345,0.166,0.239,0.166,0x576861,40,20)
                else:
                    for m in range(3):
                        var a=mid-0.304+Float32(m)*0.307
                        var tall=0.187+0.119*rnd(seed+m)
                        s.put(x-0.107,h+0.024+tall/2,a,0.174,tall,0.174,0xE4DECC if m!=1 else 0x626F66,40,2)
                        s.put(x-0.107,h+0.043+tall,a,0.184,0.038,0.184,OAK,1,2)
                        s.put(x-0.107,h+0.076+tall,a,0.037,0.039,0.037,BRONZE,2,3)
        else:
            cupboard(s,x,mid,bank,finish,brass)
    canopy(s,x,z)
    # Inset glass hob, steel oven bevels, controls and black enamel oven door.
    s.put(x,0.986,z,0.58,0.012,0.72,0x151719,42,1)
    for i in range(4):
        s.put(x-0.134+Float32(i%2)*0.262,0.993,z-0.173+Float32(i//2)*0.345,0.221,0.005,0.221,0x8A8782,2,6)
    kettle(s,x-0.124,z+0.162)
    s.put(x+0.378,0.497,z,0.037,0.811,0.579,steel,41,1)
    s.put(x+0.402,0.458,z,0.025,0.582,0.545,0x171C1D,42,1)
    s.put(x+0.413,0.434,z,0.009,0.362,0.439,0x302F29,42,1)
    s.put(x+0.406,0.829,z,0.029,0.129,0.567,INK,2,1)
    for i in range(4):
        s.put(x+0.431,0.828,z-0.211+Float32(i)*0.139,0.057,0.051,0.057,steel,41,2,0,0,PI/2)
        s.put(x+0.461,0.844,z-0.211+Float32(i)*0.139,0.003,0.012,0.004,LINEN,0)
    for k in [-1,1]:
        s.put(x+0.435,0.707,z+Float32(k)*0.215,0.094,0.031,0.031,steel,41,1)
    s.put(x+0.479,0.707,z,0.034,0.51,0.033,steel,41,2,0,PI/2)
    # Knife block and a wooden board behind the coffee station.
    s.put(x-0.068,1.084,z-0.633,0.16,0.211,0.167,OAK,1,1)
    for k in range(3):
        s.put(x-0.109,1.23,z-0.684+Float32(k)*0.049,0.036,0.155,0.027,EBONY,2,1,0,0,0.315)
    # Espresso machine, milk cups and a slatted draining board.
    barista(s,x,z,seed)
    var v0=z-1.16
    s.put(x-0.094,1.189,v0,0.316,0.424,0.379,0x343335,2,1)
    s.put(x+0.094,1.337,v0,0.196,0.131,0.382,0x9D9689,2,1)
    s.put(x+0.157,1.016,v0,0.27,0.071,0.377,0x393635,2,1)
    for i in [-1,1]:
        var a=Float32(i)
        s.put(x+0.141,1.25,v0+a*0.093,0.075,0.077,0.078,CHAR,2,2)
        s.put(x+0.194,1.334,v0+a*0.139,0.021,0.056,0.057,EBONY,2,3)
        s.put(x+0.155,1.111,v0+a*0.083,0.107,0.121,0.107,LINEN,40,36)
        s.put(x+0.155,1.159,v0+a*0.083,0.095,0.004,0.095,0x5E341E,40,2)
        s.put(x+0.161,1.115,v0+a*0.145,0.063,0.013,0.075,LINEN,40,12,0,0,PI/2)
        s.put(x+0.203,1.314,v0+a*0.049,0.015,0.012,0.021,0xFF9F52,4)
    for j in range(5):
        s.put(x,0.996,z+1.216+Float32(j)*0.043,0.432,0.031,0.028,OAK,1,1)
    s.put(x+0.031,1.036,z+1.322,0.22,0.036,0.213,LINEN,0,5)
    s.put(x+0.031,1.062,z+1.322,0.235,0.021,0.239,LINEN,0,2)
    s.put(x-0.239,1.146,z+0.472,0.044,0.336,0.245,0x89522D,1,1,0,0,0.084)
    s.put(x-0.249,1.342,z+0.472,0.039,0.143,0.054,0x89522D,1,1,0,0,0.084)
    s.put(x-0.18,1.074,z+0.414,0.087,0.192,0.087,0x70846B,2,2)
    s.put(x-0.18,1.189,z+0.414,0.044,0.056,0.042,BRONZE,2,2)
    s.put(x-0.18,1.066,z+0.414,0.09,0.077,0.09,0xF2E8D9,0,2)
    s.put(x-0.18,1.222,z+0.414,0.017,0.044,0.017,EBONY,2,10)
    s.put(x-0.156,1.243,z+0.414,0.068,0.013,0.023,EBONY,2,1)
    s.put(x+0.431,0.604,z+0.581,0.097,0.416,0.236,LINEN if seed%3 else 0xB3AC96,22,35)
    warm(s,x+0.182,1.626,z,0.948)
    s.light(x+0.273,1.591,z+0.872,0.37,0.314,0.231)
    s.light(x+0.216,1.581,z-0.887,0.454,0.387,0.299)

def bath(mut s:Set,x:Float32,z:Float32,a:Float32):
    # x is centre. Doorway faces the centre aisle, on side 'a'.
    s.put(x,0.018,z,1.96,0.03,2.65,0xBAA996,12)
    for i in [-1,1]:
        s.solid(x,1.5,z+1.34*Float32(i),2.03,3,0.096,0xDACFC2,3)
    s.solid(x-a*0.976,1.5,z,0.097,3,2.69,PLASTER,12)
    s.solid(x+a*0.974,1.5,z+0.62,0.097,3,1.45,PLASTER,20)
    s.put(x+a*0.974,2.68,z-0.708,0.1,0.64,1.36,PLASTER,20)
    var code=selection(s,61,27)
    washstand(s,x-a*0.661,z-0.64,a,code%10)
    s.put(x-a*0.642,0.936,z-0.64,0.57,0.061,1.25,s.finish.top,28,1)
    looking_glass(s,x-a*0.884,z-0.64,a,code//10)
    s.put(x-a*0.546,1.005,z-0.225,0.197,0.068,0.208,0xD7D0BC,40,23)
    s.put(x-a*0.541,1.052,z-0.226,0.089,0.049,0.111,LINEN,40,7)
    s.put(x-a*0.758,1.165,z-1.066,0.091,0.39,0.091,0x415953,40,20)
    for k in range(5):
        var q=Vec3(x-a*(0.732+0.073*sin(Float32(k*3))),1.392+rnd(k)*0.183,z-1.029+0.157*cos(Float32(k*4)))
        s.rod(Vec3(x-a*0.758,1.314,z-1.066),q,0.004,0x405D38,1)
        s.put(q.x,q.y,q.z,0.082,0.154,0.064,0x587149,26,26,Float32(k)*2.7,0.781)
    # The bowl's foot meets the stone top at y=0.967. The drain sits on
    # the inside of the curved ceramic floor, just above the glaze.
    s.put(x-a*0.619,1.043,z-0.64,0.464,0.156,0.531,0xFFFDF7,40,23)
    s.put(x-a*0.619,0.998,z-0.64,0.079,0.008,0.079,0x504D47,41,2)
    s.put(x-a*0.619,1.004,z-0.64,0.062,0.01,0.062,BRONZE,41,2)
    s.put(x-a*0.884,1.106,z-0.64,0.043,0.284,0.043,BRONZE,41,2)
    s.put(x-a*0.884,0.983,z-0.64,0.079,0.034,0.079,BRONZE,41,2)
    amenities(s,x-a*0.458,0.967,z-1.069,a,True)
    s.put(x-a*0.796,1.511,z+0.229,0.032,0.487,0.032,BRONZE,41,2,0,PI/2)
    for j in [-1,1]:
        s.put(x-a*0.861,1.511,z+0.229+0.226*Float32(j),0.143,0.036,0.036,BRONZE,41,2,0,0,PI/2)
    s.put(x-a*0.796,1.242,z+0.223,0.167,0.593,0.379,0xF3F0EA,38,35,0 if a>0 else PI)
    s.put(x-a*0.759,1.291,z-0.64,0.28,0.141,0.037,BRONZE,41,25)
    s.put(x-a*0.634,1.204,z-0.64,0.044,0.059,0.044,BRONZE,41,2)
    s.put(x-a*0.634,1.177,z-0.64,0.047,0.012,0.047,0x55504D,41,2)
    s.put(x-a*0.879,1.054,z-0.531,0.053,0.178,0.053,BRONZE,41,2)
    s.put(x-a*0.831,1.139,z-0.531,0.134,0.019,0.018,BRONZE,41,1)
    plumbing(s,x,z,a)
    art(s,x+a*0.447,1.708,z+1.259,0.51,0.669,abs(s.theme*7+s.edition*3),2)
    spot(s,x,z,1.45)
