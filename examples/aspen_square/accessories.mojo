"""Countertop and bath fittings in the suite's local frame, in metres."""
from std.math import sin, cos
from flint.core.math import Vec3
from kit import Set, LINEN, BRONZE, INK, EBONY, PI, rnd


def barista(mut s:Set,x:Float32,z:Float32,seed:Int):
    var c=z-1.16
    var steel=0xC9C6BB
    # Rolled bezel, analogue pressure gauge, pointer and pivot.
    s.put(x+0.197,1.35,c,0.086,0.019,0.086,steel,41,2,0,0,PI/2)
    s.put(x+0.208,1.35,c,0.069,0.006,0.069,0xF9EED4,40,2,0,0,PI/2)
    s.rod(Vec3(x+0.213,1.345,c),Vec3(x+0.213,1.373,c-0.013),0.004,INK)
    s.put(x+0.213,1.345,c,0.011,0.006,0.011,EBONY,2,10,0,0,PI/2)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(x+0.143,1.219,c+a*0.093,0.082,0.023,0.082,steel,41,2)
        s.put(x+0.143,1.198,c+a*0.093,0.024,0.021,0.024,steel,41,2)
        s.put(x+0.194,1.334,c+a*0.139,0.073,0.009,0.073,steel,41,2,0,0,PI/2)
    for k in range(6):
        s.put(x+0.089+Float32(k)*0.034,1.052,c,0.014,0.005,0.352,steel,41,1)
    # A pot of kitchen herbs in the strip between the machine and knives.
    var u=x+0.11
    var v=z-0.698
    var glaze=0xA3583A if seed%3==0 else 0xDCD6C3 if seed%3==1 else 0x576968
    s.put(u,1.039,v,0.142,0.119,0.142,glaze,40,5)
    s.put(u,1.099,v,0.149,0.059,0.149,glaze,40,12)
    s.put(u,1.10,v,0.114,0.009,0.114,0x433128,1,2)
    for j in range(9):
        var a=Float32(j)*2.399+0.4*rnd(seed)
        var t=Float32(j)/8
        var r=0.074-0.058*t
        var h=0.127+0.089*t
        s.put(u+r*sin(a),1.126+0.078*t,v+r*cos(a),0.087,h,0.079,0x568335 if j%2==0 else 0x416438,26,26,a,1.141-0.878*t)


def amenities(mut s:Set,x:Float32,y:Float32,z:Float32,a:Float32,dispenser:Bool):
    var glass=0x5F3920 if s.theme%3==1 else 0x324A42 if s.theme%3==2 else 0x393432
    for k in [-1,1]:
        var v=z+Float32(k)*0.061
        var h=Float32(0.149 if k==1 else 0.132)
        s.put(x,y+h/2,v,0.074,h,0.074,glass,40,18)
        s.put(x,y+h*0.46,v,0.077,h*0.51,0.077,0xE7DFCF if k==1 else 0xB6AC98,0,19)
        s.put(x,y+h+0.006,v,0.043,0.03,0.043,BRONZE,41,2)
        if dispenser:
            s.put(x,y+h+0.027,v,0.016,0.02,0.016,EBONY,2,10)
            s.put(x+a*0.019,y+h+0.038,v,0.066,0.01,0.022,EBONY,2,1)


def plumbing(mut s:Set,x:Float32,z:Float32,a:Float32):
    # Keep the original walk envelope. Closed oval seat, vitreous china
    # pedestal and a cistern separated by a charcoal gasket.
    var u=x+a*0.56
    var white=0xFAF9F4
    var steel=0xBEBBB2
    s.block(u,z+0.854,0.468,0.66)
    s.put(u,0.173,z+0.921,0.32,0.29,0.481,white,40,5)
    s.put(u,0.325,z+0.834,0.444,0.213,0.611,white,40,18)
    s.put(u,0.442,z+0.807,0.441,0.033,0.554,0x9F9991,40,18)
    s.put(u,0.473,z+0.807,0.454,0.051,0.572,white,40,18)
    s.put(u,0.619,z+1.15,0.46,0.452,0.174,white,40,1)
    s.put(u,0.854,z+1.15,0.471,0.032,0.183,white,40,1)
    s.put(u,0.872,z+1.149,0.069,0.012,0.069,steel,41,2)
    # Tiled shower surround, grooved pan, drain and thermostat assembly.
    var v=x-a*0.518
    var panel=0xC4C5BF if s.edition%3==1 else 0xE9E5DE
    s.put(x-a*0.485,1.47,z+1.277,0.93,2.94,0.034,panel,12)
    s.put(x-a*0.034,1.47,z+1.257,0.019,2.94,0.016,BRONZE,41,1)
    s.put(x-a*0.502,0.055,z+0.788,0.892,0.088,0.97,white,40,1)
    s.put(x-a*0.502,0.103,z+1.152,0.628,0.008,0.063,steel,41,1)
    s.put(x-a*0.502,0.108,z+1.152,0.602,0.005,0.012,INK,2)
    s.put(v,1.67,z+1.219,0.029,1.122,0.029,BRONZE,41,2)
    s.put(v,1.126,z+1.238,0.168,0.055,0.168,BRONZE,41,2,0,PI/2)
    s.put(v,1.126,z+1.194,0.103,0.047,0.103,0x393937,41,2,0,PI/2)
    s.put(v,1.126,z+1.162,0.091,0.046,0.091,BRONZE,41,2,0,PI/2)
    s.rod(Vec3(v,1.126,z+1.14),Vec3(v-a*0.042,1.039,z+1.14),0.021,BRONZE,41)
    s.put(v,2.199,z+1.02,0.257,0.036,0.257,BRONZE,41,2)
    s.put(v,2.18,z+1.02,0.234,0.013,0.234,0x4E514F,41,2)
    s.put(v,2.229,z+1.14,0.034,0.305,0.034,BRONZE,41,2,0,PI/2)
    s.put(x-a*0.83,1.383,z+1.091,0.221,0.037,0.354,s.finish.top,28,1)
    amenities(s,x-a*0.811,1.401,z+1.101,a,False)
