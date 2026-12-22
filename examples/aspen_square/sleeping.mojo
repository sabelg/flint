"""Headboard and bedside joinery fitted within the standard king bed alcove."""
from kit import Set, PI, EBONY
from flint.core.math import Vec3


def shaped_back(mut s:Set,x:Float32,z:Float32,a:Float32,model:Int):
    var wood=s.finish.wood
    var paint=s.finish.paint
    var metal=s.finish.metal
    var u=x-a*0.913
    if model==1:
        # Scalloped channels step down from the deep central bolster.
        s.put(x-a*0.997,0.714,z,0.133,1.328,2.182,wood,1,1)
        for j in range(11):
            var t=Float32(j-5)*0.2
            var height=0.913-0.194*t*t
            s.put(u,0.685+height/2,z+t*0.986,0.169,height,0.198,paint,35,7)
    elif model==2:
        # Suspended leather slings on a brass rail and a pair of oak uprights.
        s.put(x-a*1.01,0.708,z,0.102,1.344,2.249,wood,19,1)
        s.put(x-a*0.935,1.557,z,0.042,2.293,0.042,metal,41,2,0,PI/2)
        for j in [-1,1]:
            var v=z+Float32(j)*0.537
            s.put(x-a*0.997,1.096,z+Float32(j)*1.084,0.138,1.014,0.084,wood,1,1)
            s.put(u,1.104,v,0.168,0.764,1.041,0xAE8262,5,7)
            for k in [-1,1]:
                var t=v+Float32(k)*0.369
                s.put(u+a*0.038,1.496,t,0.061,0.167,0.068,0x61442D,5,1,0,0,a*0.362)
                s.put(u+a*0.081,1.452,t,0.019,0.027,0.027,metal,41,3)
    elif model==6:
        # A low framed daybed back with two loose cushions and a full top rail.
        s.put(x-a*0.995,0.793,z,0.139,1.474,2.253,wood,1,1)
        s.put(x-a*0.942,1.562,z,0.198,0.076,2.298,wood,1,1)
        for k in [-1,1]:
            var t=Float32(k)
            s.put(u,1.164,z+0.519*t,0.161,0.759,1.019,s.finish.sofa,35,7)
            s.put(u,1.119,z+1.104*t,0.211,0.875,0.066,metal,41,1)
    elif model==7:
        # Rustic slab shutters with iron straps, studs and a shadow gap.
        s.put(x-a*1.014,0.793,z,0.091,1.497,2.27,EBONY,1,1)
        for k in range(5):
            s.put(x-a*0.939,0.831,z+Float32(k-2)*0.449,0.078,1.459,0.442,wood,1,1)
        for j in [-1,1]:
            var v=z+Float32(j)*0.951
            s.put(x-a*0.888,1.107,v,0.026,0.881,0.077,EBONY,2,1)
            for y in [0.882,1.436,1.514]:
                s.put(x-a*0.871,Float32(y),v,0.021,0.029,0.029,metal,41,3)
    elif model==8:
        # Padded wingback with a pair of shallow returns and a contrasting welt.
        s.put(x-a*0.988,0.789,z,0.142,1.507,2.154,wood,1,1)
        for k in range(4):
            s.put(u,0.753+Float32(k)*0.237,z,0.172,0.232,2.058,paint,35,7)
        for j in [-1,1]:
            var v=z+Float32(j)*1.071
            s.put(x-a*0.833,1.008,v,0.444,1.121,0.091,s.finish.sofa,35,7)
            s.put(x-a*0.611,1.011,v,0.023,1.034,0.027,metal,41,2)
    else:
        # Alternating upholstery cassettes in a dark bronze frame.
        s.put(x-a*1.004,0.825,z,0.124,1.532,2.236,EBONY,1,1)
        for i in range(5):
            for j in range(2):
                s.put(u,0.93+Float32(j)*0.415,z+Float32(i-2)*0.433,0.158,0.409,0.425,s.finish.sofa if (i+j)%2 else s.finish.curtain,35,7)
        s.put(x-a*0.94,1.586,z,0.158,0.031,2.247,metal,41,1)


def nightstand(mut s:Set,x:Float32,z:Float32,a:Float32,model:Int):
    # The lamp, clock and book groups all share a top at y=0.578.
    var wood=s.finish.wood
    var metal=s.finish.metal
    var stone=s.finish.top
    s.block(x,z,0.56,0.465,0.55)
    var round_table=model==2 or model==6
    if round_table:
        # Oval travertine drum, or a pedestal with a spun metal foot.
        s.put(x,0.556,z,0.619,0.044,0.516,stone,28,19)
        s.put(x,0.528,z,0.571,0.021,0.467,metal,41,19)
        s.put(x,0.049,z,0.463,0.074,0.416,EBONY,1,19)
        if model==2:
            s.put(x,0.298,z,0.469,0.433,0.413,wood,19,19)
        else:
            s.put(x,0.303,z,0.091,0.454,0.091,metal,41,2)
            for i in range(3):
                s.put(x,0.145+Float32(i)*0.147,z,0.194,0.14,0.194,wood,1,3)
        return
    var hanging=model==1 or model==5 or model==8
    var leg=model==3 or model==7 or model==9
    var floor=Float32(0.348 if hanging else 0.309 if leg else 0.06)
    var height=0.54-floor
    s.put(x,0.556,z,0.598,0.044,0.504,wood if model==1 or model==9 else stone,1 if model==1 or model==9 else 28,1)
    s.put(x,(0.54+floor)/2,z,0.552,height,0.463,wood,1,1)
    if hanging:
        s.put(x-a*0.32,0.446,z,0.103,0.236,0.419,wood,1,1)
        if model==5:
            # Exposed folded supports beneath the suspended drawer.
            for k in [-1,1]:
                var v=z+0.177*Float32(k)
                s.rod(Vec3(x-0.313*a,0.192,v),Vec3(x+0.161*a,0.351,v),0.022,metal,41)
                s.put(x-0.313*a,0.28,v,0.041,0.207,0.039,metal,41,1)
        if model==8:
            s.put(x-a*0.293,0.251,z,0.081,0.301,0.429,wood,1,1)
            s.put(x,0.144,z,0.563,0.048,0.451,wood,1,1)
    elif leg:
        for j in [-1,1]:
            var t=Float32(j)
            if model==3:
                s.put(x,0.174,z+t*0.204,0.536,0.301,0.042,wood,1,1)
            else:
                for k in [-1,1]:
                    s.put(x+0.22*Float32(k),0.169,z+t*0.196,0.041,0.305,0.041,metal,41,10)
        if model!=9:
            s.put(x,0.081,z,0.504,0.037,0.426,wood,1,1)
    else:
        s.put(x,0.046,z,0.491,0.078,0.415,EBONY,1,1)
    var n=2 if model==0 else 3 if model==4 else 1
    for k in range(n):
        var y=floor+height*(Float32(k)+0.5)/Float32(n)
        s.put(x+a*0.281,y,z,0.025,height/Float32(n)-0.01,0.447,s.finish.paint if model==5 or model==3 else wood,19 if model==5 or model==7 else 1,1)
        if model==1 or model==3 or model==5 or model==9:
            s.put(x+a*0.304,y,z,0.036,0.042,0.042,metal,41,3)
        else:
            s.put(x+a*0.304,y,z,0.038,0.019,0.151,metal,41,1)
