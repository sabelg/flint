"""Off-property street elevations and planted edges for the two gallery approaches."""
from std.math import sin, cos
from flint.core.math import Vec3
from kit import Set, CHAR, PI, SNOW, BRICK, EBONY, TRIM, BRONZE, LINEN, OAK, rnd
from interior import warm
from alpine import copper_roof
from promenade import upper_eaves, retail_case, iron_balcony, bay_window

def _window_order(mut s:Set,x:Float32,y:Float32,w:Float32,style:Int,stone:Int,trim:Int):
    # Facade joinery is placed forward of the base flashing. Segmental
    # arches are built of individually pitched wedge courses, not decals.
    if style==0 or style==5:
        var radius=w*0.837
        var chord=Float32(0.174)
        for i in range(9):
            var t=Float32(i-4)*chord
            var drop=0.052 if i==4 else 0.0
            var u=x+sin(t)*radius
            var v=y+0.955+radius*(cos(t)-0.768)
            s.put(u,v,0.157,radius*chord*0.967,0.199+Float32(drop),0.233,0xC4AE91 if i==4 else stone,3,0,0,0,-t)
        for j in [-1,1]:
            var u=x+Float32(j)*(w/2+0.094)
            s.put(u,y-0.014,0.115,0.154,1.936,0.179,stone,3)
            s.put(u,y+0.895,0.162,0.264,0.122,0.227,0xC8B393,28)
    elif style==1:
        # Wood shutters on strap hinges, stopping clear of the stone sill.
        for j in [-1,1]:
            var u=x+Float32(j)*(w/2+0.285)
            s.put(u,y,0.048,0.325,1.921,0.198,0x384A42,19)
            for n in [-1,1]:
                s.put(u,y+Float32(n)*0.614,0.153,0.311,0.059,0.037,0x2A302A,2)
    elif style==2 or style==6:
        # Thin projecting cap with two outriggers on the lintel.
        s.put(x,y+1.121,0.274,w+0.626,0.115,0.833,trim,1,0,0,0.144)
        s.put(x,y+1.193,0.274,w+0.641,0.066,0.841,SNOW,11,0,0,0.144)
        s.put(x,y+1.029,0.678,w+0.624,0.091,0.059,0x28353A,2)
        for j in [-1,1]:
            var u=x+Float32(j)*(w/2+0.113)
            s.put(u,y+0.875,0.279,0.074,0.512,0.083,trim,1,0,0,0.966)
    elif style==3:
        # Slightly offset metal casements with a row of divided transoms.
        s.put(x,y+0.339,0.131,w+0.048,0.063,0.078,trim,2)
        for j in [-1,1]:
            s.put(x+Float32(j)*w*0.252,y+0.625,0.137,0.037,0.57,0.077,trim,2)
    else:
        for j in [-1,1]:
            s.put(x+Float32(j)*(w/2+0.143),y+0.019,0.132,0.184,2.085,0.327,trim,1)
        s.put(x,y+1.094,0.183,w+0.649,0.187,0.391,stone,3)
        s.put(x,y+1.217,0.189,w+0.717,0.068,0.476,0xC5B599,28)


def _awning(mut s:Set,i:Int,tint:Int,trim:Int):
    # Two fabric shades, a single full-width awning, a shallow zinc
    # marquee, or the original open glass front on the smaller businesses.
    var form=(i*3+i//4)%7
    if form==0:
        s.put(0,2.869,0.339,7.101,0.112,0.746,trim,2)
        for j in [-1,1]:
            var u=Float32(j)*2.048
            s.put(u,2.742,0.651,2.708,0.187,0.089,trim,1)
            for n in range(8):
                s.put(u+(Float32(n)-3.5)*0.336,2.403,0.714,0.032,0.292,0.049,trim,2)
    elif form==1 or form==4:
        var d=Float32(1.163 if form==1 else 1.497)
        var w=Float32(2.274 if form==1 else 7.122)
        s.put(0,2.778,d/2,w,0.126,d,trim,1)
        s.put(0,2.866,d/2,w+0.123,0.063,d+0.146,0x3D4D50,2)
        s.put(0,2.941,d/2,w+0.136,0.112,d+0.151,SNOW,11)
        s.put(0,2.773,d-0.011,w+0.041,0.163,0.093,trim,2)
        s.put(0,2.689,d-0.078,w-0.113,0.024,0.031,0xFBD697,4)
        for j in [-1,1]:
            var u=Float32(j)*(w/2-0.192)
            s.rod(Vec3(u,3.337,0.158),Vec3(u,2.904,d-0.1),0.035,CHAR)
            s.put(u,3.315,0.121,0.125,0.162,0.17,CHAR,2)
    else:
        var split=form==3 or form==6
        var count=2 if split else 1
        var width=Float32(2.791 if split else 7.054)
        var depth=1.201+0.379*rnd(i*91)
        var fall=0.231+0.092*rnd(i*113)
        var lower=2.988-depth*sin(fall)
        var front=0.079+depth*cos(fall)
        for k in range(count):
            var x=Float32(2*k-1)*2.071 if split else Float32(0)
            s.put(x,(2.988+lower)/2,(0.079+front)/2,width,0.059,depth,tint,5,0,0,fall)
            s.put(x,lower-0.069,front,width+0.011,0.18,0.047,tint,5)
            s.put(x,lower-0.143,front+0.027,width+0.014,0.022,0.014,0xD8B88A,5)
            s.put(x,(3.147+lower)/2,(0.079+front)/2,width+0.021,0.111,depth+0.022,SNOW,11,0,0,fall)
            if form==3 or form==5:
                var panels=5 if split else 13
                for stripe in range(panels):
                    var u=x+width*((Float32(stripe)+0.5)/Float32(panels)-0.5)
                    s.put(u,(3.055+lower)/2,(0.079+front)/2,width*0.367/Float32(panels),0.011,depth,0xD6C6A6,5,0,0,fall)
                    s.put(u,lower-0.054,front+0.024,width*0.367/Float32(panels),0.15,0.009,0xD6C6A6,5)
            for j in [-1,1]:
                var u=x+Float32(j)*(width/2-0.106)
                s.rod(Vec3(u,2.231,0.172),Vec3(u,lower-0.026,front-0.058),0.041,trim)


def _shop_sash(mut s:Set,x:Float32,y:Float32,w:Float32,trim:Int,style:Int,k:Int,profile:Int):
    # The solid rear wall stops at -49 mm. The inner room, shade, casement
    # and glazed fascia occupy distinct planes within the 22 cm deep reveal.
    var lit=rnd(k*89+5)
    var inside=0xFFCA83 if lit>0.61 else 0xA37553 if lit>0.352 else 0x415165
    if profile<3:
        s.put(x,y,0.01,w+0.193,2.008,0.158,trim,1)
        s.put(x,y,0.094,w,1.858,0.027,inside,16)
        return
    var cover=0xAF9779 if style%3==0 else 0xCDBAA3 if style%3==1 else 0x87928A
    var plane=0.132+0.05*rnd(k*163)
    s.put(x,y,-0.025,w+0.024,1.861,0.033,inside,16,0,0,0,0,1)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(x+a*(w/2+0.041),y,0.068,0.089,1.991,0.231,trim,1)
        s.put(x,y+a*0.946,0.067,w+0.127,0.078,0.23,trim,1)
    if profile==3 or profile==4 or profile==5:
        # Woven shades descend at independent heights, finished by a
        # weighted hem or a handful of painted horizontal louvers.
        var drop=0.276+1.167*rnd(k*811+349)
        s.put(x,y+0.903-drop/2,0.031,w-0.04,drop,0.036,cover,5)
        s.put(x,y+0.893-drop,0.047,w-0.015,0.062,0.058,0x80684D,1)
        if profile==3:
            for j in range(1,6):
                s.put(x,y+0.908-drop*Float32(j)/6,0.059,w-0.051,0.029,0.034,0x806F5D,1,0,0,0.382)
    elif profile==6:
        # Two tucked fabric panels with unequal gathers.
        for j in [-1,1]:
            var width=w*(0.097+0.21*rnd(k*19+j))
            var u=x+Float32(j)*(w-width)/2
            s.put(u,y,0.041,width,1.811,0.064,cover,5)
            for t in range(3):
                s.put(u+Float32(t-1)*width*0.298,y,0.071,width*0.17,1.798,0.039,cover,5)
    elif profile==8:
        # Two books and a low brass reading light on a window ledge.
        var u=x+w*(rnd(k*44)*0.583-0.307)
        s.put(u,y-0.846,0.066,0.387,0.091,0.122,0x755941,1)
        s.put(u-0.037,y-0.77,0.065,0.365,0.062,0.123,0x994A34,1)
        s.put(u,y-0.718,0.067,0.192,0.043,0.122,BRONZE,2)
        s.put(u,y-0.592,0.067,0.032,0.227,0.031,BRONZE,2)
        s.put(u,y-0.413,0.067,0.387,0.203,0.103,0xD0A271,5,4)
        s.put(u,y-0.51,0.069,0.314,0.029,0.109,0xFAD79F if lit>0.52 else 0xBAA788,4 if lit>0.52 else 5)
    elif profile==7:
        var u=x+w*(rnd(k+923)*0.681-0.332)
        s.put(u,y-0.748,0.05,0.209,0.277,0.123,0x9B6545 if k%2 else 0xBAA783,5)
        for j in range(5):
            var t=Float32(j-2)
            s.put(u+t*0.031,y-0.537+0.161*rnd(k+j),0.049,0.107,0.338,0.103,0x48603E,26,26,0.26,0.02,-t*0.476)
    s.put(x,y,plane,w,1.839,0.008,0xCAD8D8,27)
    s.put(x,y,plane+0.014,0.046,1.872,0.047,trim,2)
    s.put(x,y+0.334,plane+0.014,w,0.041,0.057,trim,2)


def shopfront(mut s:Set,x:Float32,z:Float32,a:Float32,i:Int):
    # Window displays sit behind the cast-iron piers. +Z points into the street.
    s.at(x,0,z,-a)
    var w=Float32(8.356)
    var h=Float32(6.214 if i%5==0 or i%5==2 else 9.049)+0.62*rnd(i*71+919)
    var colours:List[Int]=[0x894C3B,0xB29B78,0x55392B,0x924331,0x736B5D,0x523B2F,0x95816B]
    var c=colours[i%7]
    var kind=10 if i%3==0 else 3 if i%3==1 else 19
    var trim=0x313535 if i%3==0 else 0x594434 if i%3==1 else 0x2C3939
    s.put(0,h/2,-4.884,w,h,9.671,c,kind)
    s.put(0,0.177,0.124,w,0.461,0.412,0x806F5D,3)
    s.put(0,3.009,0.117,w+0.065,0.331,0.387,trim,1)
    s.put(0,3.205,0.136,w+0.145,0.107,0.503,0xA49C8C,28)
    s.put(0,h-0.217,0.091,w+0.161,0.31,0.309,trim,1)
    s.put(0,h-0.019,-4.545,w+0.249,0.157,10.424,CHAR,2)
    s.put(0,h+0.14,-4.545,w+0.307,0.196,10.462,SNOW,11,1)
    s.put(-2.448,h+0.54,-1.837,0.712,1.483,0.894,c,10)
    s.put(-2.448,h+1.276,-1.837,0.899,0.077,1.118,TRIM,2)
    var corbels=6+(i*7)%8
    for j in range(corbels):
        var u=(Float32(j)/Float32(corbels-1)-0.5)*(w-0.593)
        s.put(u,h-0.311,0.261,0.148,0.328,0.472,trim,1)
    if i%3==0:
        s.put(0,h-0.118,0.314,w+0.092,0.119,0.631,0xB09E87,28)
    elif i%3==2:
        s.put(0,h-0.456,0.152,w,0.092,0.309,trim,1)
        s.put(0,h-0.521,0.163,w+0.047,0.059,0.361,0x916C44,2)
    if i%4==1 or i%4==2:
        # A second roof behind the cornice breaks up the skyline.
        for j in [-1,1]:
            s.put(0,h+0.761,-4.699+2.476*Float32(j),8.421,0.109,5.184,0x3B4546,2,0,0,0.287*Float32(j))
            s.put(0,h+0.909,-4.699+2.476*Float32(j),8.491,0.204,5.241,SNOW,11,0,0,0.287*Float32(j))
    upper_eaves(s,w,h,trim,i)
    copper_roof(s,h,w,i,trim)
    var floors=1 if h<8 else 2
    for k in range(floors):
        var y=4.544+Float32(k)*2.763
        var order=(i*3+i//5)%8
        var panes=2 if order==2 or order==3 else 3 if i%2 or order==0 or order==1 or order==5 else 4
        for j in range(panes):
            var t=(Float32(j)-Float32(panes-1)*0.5)*7.452/Float32(panes)
            var width=Float32(2.487 if panes==2 else 1.387 if panes==3 else 1.097)
            if panes==3 and j==1:
                width+=0.137+0.211*rnd(i*43)
            if panes==2 and order==3:
                width+=0.352
            if i%4!=1 or j%2!=0:
                # A different sash treatment in each bay of this row.
                var key=i*173+k*101
                var profile=(Int(9.97*rnd(key*177+907))+j*3)%10
                _shop_sash(s,t,y,width,trim,order,key+j*401,profile)
            s.put(t,y-0.999,0.133,width+0.357,0.152,0.337,0xB09D84,3)
            s.put(t,y+1.048,0.085,width+0.244,0.144,0.293,trim,1)
            if i%4==1 and j%2==0:
                bay_window(s,t,y,width,trim,i+j+k)
            elif (i%4==2 or i%5==3) and k==0:
                iron_balcony(s,t,y,width,i+j+2*k)
            if i%4!=1 or j%2!=0:
                _window_order(s,t,y,width,order,0x9A8163 if i%2 else 0xAE9D87,trim)
    for j in [-1,1]:
        var v=Float32(j)
        var u=3.791*v
        s.put(u,1.531,0.18,0.779,3.052,0.432,c,kind)
        s.put(u,0.368,0.248,0.893,0.804,0.604,0x776A5E,3)
        s.put(u,2.339,0.531,0.191,0.55,0.199,CHAR,2)
        s.put(u,2.316,0.631,0.144,0.381,0.114,0xFFDA90,4)
    var tint:List[Int]=[0x594031,0x263F3D,0x384456,0x933F2C,0xA48451,0x303237]
    # Tenant order along Cooper, then Durant. No adjacent pair repeats
    # and no two directly opposing addresses share a display.
    var cooper:List[Int]=[1,3,4,0,1,2,4,3,0,2,1,5,0]
    var durant:List[Int]=[4,1,0,5,2,3,1,4,5,3,2,0,4]
    var style=cooper[i] if a>0 else durant[i-17]
    s.put(0,1.612,0.012,6.963,2.504,0.097,0x39312B,2)
    s.put(0,1.586,0.071,6.831,2.417,0.021,LINEN,44,0,0,0,0,Float32(style))
    for j in range(6):
        var u=Float32(j)*1.371-3.427
        s.put(u,1.558,0.173,0.087,2.692,0.204,trim,2)
    s.put(0,2.276,0.161,6.931,0.061,0.17,trim,2)
    s.put(0,0.417,0.193,7.063,0.087,0.378,0x887B69,28)
    # Inset entry door and two shallow stone steps.
    s.put(0,0.228,0.378,1.369,0.446,0.378,trim,1)
    s.put(0,0.118,0.753,1.495,0.233,0.409,0x887669,3,1)
    s.put(0,0.227,0.761,1.549,0.049,0.416,0xB09981,28,1)
    s.put(0,0.439,0.398,1.457,0.055,0.421,0xB09981,28,1)
    s.put(0,2.316,0.194,1.344,0.083,0.144,trim,2,1)
    s.put(0.51,1.11,0.269,0.042,0.731,0.067,BRONZE,2)
    retail_case(s,style,trim,i)
    _awning(s,i,tint[style],trim)
    s.at()

def bench(mut s:Set,x:Float32,z:Float32,a:Float32):
    s.at(x,0,z,a)
    s.block(0,0,1.873,0.653)
    for j in [-1,1]:
        var u=Float32(j)*0.736
        for k in [-1,1]:
            s.put(u,0.202,Float32(k)*0.214,0.061,0.455,0.066,CHAR,2,1)
        s.put(u,0.391,0,0.072,0.086,0.639,CHAR,2,1)
        s.put(u,0.643,-0.286,0.069,0.59,0.066,CHAR,2,1,0,-0.136)
        s.put(u,0.654,0.059,0.061,0.045,0.499,CHAR,2,1)
        s.put(u,0.531,0.248,0.06,0.219,0.059,CHAR,2,1)
    for k in range(5):
        s.put(0,0.453,Float32(k)*0.115-0.212,1.87,0.046,0.106,0x966446,1,1)
    for k in range(3):
        var t=Float32(k)
        s.put(0,0.616+0.117*t,-0.242-t*0.016,1.87,0.107,0.046,0x8A583B,1,1,0,-0.137)
    s.put(0,0.512,0,1.846,0.087,0.563,SNOW,11,7)
    s.at()

def pole(mut s:Set,x:Float32,z:Float32):
    s.solid(x,0.297,z,0.334,0.701,0.333,0x323232,2,2)
    s.put(x,1.93,z,0.122,3.27,0.122,0x373636,2,2)
    for h in [0.579,0.669,3.283,3.36,3.461]:
        s.put(x,Float32(h),z,0.203,0.048,0.203,BRONZE,2,2)
    s.put(x,3.566,z,0.507,0.268,0.507,TRIM,2,5)
    s.put(x,3.951,z,0.524,0.693,0.524,0xFFE2AB,4,5)
    for i in range(6):
        var a=Float32(i)*PI/3
        s.rod(Vec3(x+0.19*sin(a),3.639,z+0.19*cos(a)),Vec3(x+0.277*sin(a),4.304,z+0.277*cos(a)),0.021,CHAR)
    s.put(x,4.313,z,0.687,0.076,0.687,CHAR,2,2)
    s.put(x,4.433,z,0.667,0.217,0.667,CHAR,2,13)
    s.put(x,4.578,z,0.081,0.142,0.081,BRONZE,2,3)
    s.put(x,4.493,z,0.671,0.18,0.671,SNOW,11,13)
    warm(s,x,3.633,z,3.48)

def vessel(mut s:Set,x:Float32,z:Float32,seed:Int):
    # Cast planter, soil and three nested rings of arcing blades.
    s.solid(x,0.322,z,0.881,0.669,0.875,0x806E5C,3,5)
    s.put(x,0.659,z,0.936,0.083,0.936,0xA89981,28,2)
    s.put(x,0.698,z,0.839,0.034,0.839,0x302C25,1,2)
    s.put(x,0.741,z,0.833,0.117,0.833,SNOW,11,7)
    for j in range(28):
        var t=Float32(j)*2.4
        var u=x+0.274*cos(t)
        var v=z+0.274*sin(t)
        var length=0.351+0.507*rnd(j*17+seed)
        s.put(u,0.712+0.128*length,v,0.467,length,0.467,0x70873F,30,16,t+1.57,0.513+rnd(j+337),0.011,0.467)
        if j%3!=0:
            var rgb=0xC43A4D if seed%3==1 else 0xA06BA6 if seed%3==2 else 0xECE2CE
            s.put(u+0.089*cos(t),0.861+0.316*rnd(j+seed),v+0.089*sin(t),0.179,0.169,0.176,rgb,33,27,t,-0.283)
        else:
            s.put(u,1.012,v,0.192,0.708,0.223,0x345631,26,26,t,-0.471)

def streets(mut s:Set):
    for side in [-1,1]:
        var a=Float32(side)
        var origin=Float32(44.991 if side>0 else 42.055)
        for i in range(13):
            var x=Float32(i-6)*8.36
            shopfront(s,x,a*(origin+rnd(i+66)*0.376),a,i+(17 if side<0 else 0))
        var kerb=Float32(40.935 if side>0 else 37.181)
        s.put(0,-0.061,a*(kerb+2.33),110,0.178,4.694,0x9E948A,18)
        s.put(0,0.013,a*kerb,110,0.124,0.166,0xB8A78E,28)
        for k in range(6):
            var u=Float32(k)*16.72-41.8
            pole(s,u,a*(kerb+0.796))
            if k!=2 or side<0:
                vessel(s,u+1.103,a*(kerb+0.914),k+side+18)
            if k!=3:
                bench(s,u+3.721,a*(kerb+1.297),-a)
        for k in range(5):
            var u=Float32(k*2-4)*8.36
            s.put(u,0.027,a*(kerb-0.198),0.681,0.021,0.273,0x2B2D2D,2)
            for j in range(8):
                s.put(u+Float32(j)*0.078-0.275,0.042,a*(kerb-0.198),0.026,0.013,0.252,TRIM,2)
    for side in [-1,1]:
        var a=Float32(side)
        for k in range(4):
            var u=a*(10.418+Float32(k)*8.373)
            if k%2==1:
                bench(s,u,32.887,1)
            else:
                vessel(s,u,32.522,k+side+9)
        for k in range(2):
            var u=a*(4.369+Float32(k)*17.611)
            pole(s,u,-29.814)
            bench(s,u+2.519,-28.965,-1)
        # Bronze drain covers and scored stone joints outside the entry.
        for j in range(20):
            s.put(a*(2.064+Float32(j)*0.108),0.007,33.59,0.076,0.011,0.229,0x554E48,2)
    for i in range(6):
        var u=Float32(i-3)*2.58
        s.put(18.418,-0.032,37.594+u*0.446,2.97,0.014,0.372,0xCCC8B4,36)

def grate(mut s:Set,x:Float32,z:Float32):
    # Cast tree well with radial drainage slots recessed into the paving.
    s.put(x,0.046,z,1.331,0.034,1.331,0x3B3936,2,1)
    s.put(x,0.067,z,1.207,0.031,1.207,0x30271D,1,2)
    s.put(x,0.094,z,1.254,0.037,1.254,0x675643,2,6)
    for j in range(24):
        var a=Float32(j)*PI/12
        s.put(x+0.401*sin(a),0.086,z+0.401*cos(a),0.047,0.021,0.394,0x49423C,2,0,a)
    s.put(x,0.094,z,0.511,0.041,0.511,0x695B48,2,6)

def hanging_garden(mut s:Set,x:Float32,y:Float32,z:Float32,k:Int):
    s.put(x,y,z,1.697,0.267,0.357,0x6F4C38,1,1)
    s.put(x,y+0.121,z,1.75,0.042,0.39,TRIM,2,1)
    s.put(x,y+0.193,z,1.738,0.113,0.384,SNOW,11,7)
    for j in range(18):
        var u=x+Float32(j)*0.093-0.794
        var a=Float32(j)*2.411
        var t=rnd(k*71+j)
        s.put(u,y+0.144,z+0.141,0.406,0.47,0.32,0x658E42,30,16,a,0.55,0.24,0.6)
        s.put(u,y+0.23+t*0.15,z+0.112,0.131,0.084,0.149,0xCE4263 if k%3 else 0xFFF0DE,33,11,a)
        if j%2==0:
            s.put(u,y+0.076,z+0.223,0.296,0.333+t*0.483,0.236,0x5B7638,30,16,0.3*sin(a),0.127,0.182,0.633)

def court_face(mut s:Set):
    # Iron columns, timber soffits and brick returns frame the open stair.
    s.put(0,9.611,-6.098,6.983,0.253,8.489,0x403D39,2)
    s.put(0,9.794,-6.098,7.062,0.136,8.535,SNOW,11,1)
    s.put(0,9.531,-1.827,7.018,0.263,0.107,0x664632,1,1)
    s.put(0,9.409,-1.914,7.047,0.031,0.145,0xBE915A,2)
    for j in range(14):
        s.put(Float32(j)*0.505-3.282,9.431,-6.121,0.112,0.157,8.27,0x885B3D,1)
    for j in [-1,1]:
        s.put(Float32(j)*3.438,9.489,-6.057,0.158,0.279,8.415,0x65452F,1)
        s.put(Float32(j)*1.85,9.351,-3.739,0.245,0.044,0.245,0xFFE4B5,4,2)
        warm(s,Float32(j)*1.85,9.031,-3.739,1.997)
    for side in [-1,1]:
        var a=Float32(side)
        s.solid(3.157*a,4.799,-2.541,0.285,9.598,0.284,0x514435,1,1)
        s.put(3.157*a,0.611,-2.541,0.438,1.257,0.438,0x705645,3,1)
        for f in range(2):
            var y=3.2*Float32(f+1)
            s.put(3.163*a,y-0.041,-6.329,0.191,0.203,7.674,0x775B42,1,1)
            s.put(3.161*a,y+1.029,-6.295,0.197,0.073,7.744,0x85694B,1,1)
            s.put(3.167*a,y+1.083,-6.295,0.212,0.052,7.765,SNOW,11,1)
            s.put(3.154*a,y-0.139,-2.525,0.373,0.293,0.387,CHAR,2,1)
            for i in range(4):
                var v=-3.489-Float32(i)*1.818
                s.put(a*3.229,y+0.477,v,0.079,0.977,0.084,0x855B44,1)
                s.put(a*3.212,y-0.128,v,0.103,0.041,0.242,0xFFD899,4)
            for i in range(3):
                var v=-3.973-Float32(i)*2.653
                s.put(a*3.188,y+1.531,v,0.129,3.196,0.126,TRIM,2,1)
            hanging_garden(s,1.316*a,y+0.797,-2.318,f+side+3)
        for j in range(7):
            var u=a*(5.194+Float32(j)*3.826)
            if j%2==0:
                hanging_garden(s,u,4.013,-10.278,j+side+3)
            if j%3!=0:
                hanging_garden(s,u,7.21,-10.278,j+9)
        for j in range(2):
            var u=3.149*a
            var y=3.2*Float32(j)
            s.put(u,y+1.856,-2.332,0.233,0.411,0.194,CHAR,2,1)
            s.put(u,y+1.861,-2.22,0.15,0.304,0.079,0xFFE0A4,4,1)
            warm(s,u,y+1.852,-2.049,1.171)
    for f in range(2):
        var y=3.2*Float32(f+1)
        s.put(0,y-0.063,-2.452,6.583,0.247,0.184,0x705039,1,1)
        s.put(0,y+1.044,-2.505,6.621,0.091,0.223,0x8A6741,1,1)
        s.put(0,y+1.098,-2.505,6.612,0.051,0.23,SNOW,11)
        for k in range(10):
            s.put(Float32(k)*0.683-3.074,y+0.49,-2.461,0.061,0.929,0.063,0x855A44,1)
        for j in range(7):
            s.put(0,y-0.21,-2.66-Float32(j)*0.293,6.041,0.066,0.146,0xA97953,1)
        s.put(0,y-0.244,-2.706,5.868,0.021,0.035,0xFFBB79,4)
        warm(s,0,y-0.433,-3.316,1.991)
    for side in [-1,1]:
        var a=Float32(side)
        for k in range(7):
            var u=a*(4.867+Float32(k)*3.87)
            s.put(u,0.252,-10.066,0.531,0.522,0.514,0x595248,3,5)
            s.put(u,0.661,-10.066,0.581,0.639,0.575,0x335137,17,14)
            s.block(u,-10.066,0.458,0.493)
        for j in range(3):
            var u=a*(5.128+Float32(j)*5.667)
            s.put(u,2.906,-10.416,5.633,0.117,0.236,0x805A41,1,1)
