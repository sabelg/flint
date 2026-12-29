"""Exterior winter planting, street, hot pools and ski-town context."""
from std.math import cos,sin,abs
from kit import Set,INK,STEP,PI,OAK,CHAR,BRICK,SNOW,TRIM,EBONY,PLASTER,BRONZE,LINEN,rnd,swatch
from flint.core.math import Vec3
from fountain_recipe import SILL, HEAD, PIER, PIER_WIDTH
from interior import warm
from promenade import chaise, promenade_guard, cafe_set, stone_fall, shade_tree_bed, ring_buoy, trellis, outskirts, leaf_litter, bicycle, canopy_trim, end_elevation
from buildings import slab
from village import streets, bench, vessel, pole, grate, court_face

def aspen(mut s:Set,x:Float32,z:Float32,h:Float32,seed:Int):
    # Trunk, radial scaffold, secondary limbs and bent leafy terminal sprays.
    var root=Vec3(x,-0.067,z)
    var lean=Vec3(0.046*(rnd(seed)-0.5),1,0.052*(rnd(seed+9)-0.5))
    var trunk=0x685B4B if seed%2 else 0x85796A
    var spread=0.893+0.194*rnd(seed+782)
    var stagger=0.021+0.067*rnd(seed+41)
    for n in range(6):
        var t=Float32(n)/6
        s.rod(root+lean*(h*t*0.94),root+lean*(h*(t+0.169)*0.94),h*(0.028-0.022*t),trunk,31)
    for i in range(27):
        var k=seed*251+i*31
        var t=Float32(i)/27
        var az=Float32(i)*2.399963+Float32(seed)*1.089
        var u=Vec3(sin(az),0,cos(az))
        var v=Vec3(cos(az),0,-sin(az))
        var run=h*(0.17+0.104*rnd(k))*(1-0.756*t*t)*spread
        if z>30 and z+u.z*run<30.515:
            u.z=max(u.z,(30.515-z)/run)
        var start=root+lean*(h*(0.204+t*0.656+stagger*(rnd(k+984)-0.5)))
        var knee=start+u*(0.446*run)+Vec3(0,h*(0.067+0.093*rnd(k+1)),0)
        s.rod(start,knee,h*(0.012-0.006*t),trunk,31)
        for j in range(3):
            var e=k+j*5
            var branch=knee+(u*(0.403+0.197*rnd(e+4))+v*(Float32(j-1)*0.505))*run+Vec3(0,h*(0.03+rnd(e+2)*0.108),0)
            if z>30 and z<35:
                branch.z=max(branch.z,31.896)
            elif z< -29 and z> -34:
                branch.z=min(branch.z,-28.981)
            if z<9 and z>0:
                branch.z=min(branch.z,8.731)
                if x < -29:
                    branch.z=max(branch.z,0.133)
            s.rod(knee,branch,0.0053*h,0x564337,31)
            if j==1 and i%2==0:
                # Drooping terminal branchlets break up the straight canopy edge.
                var taper=(0.114-0.067*t)*h
                var tip=branch+v*(taper*0.653)+Vec3(0,-0.451*taper,0)
                if z>30 and z<35:
                    tip.z=max(tip.z,31.776+taper*0.819)
                elif z> -34 and z< -29:
                    tip.z=min(tip.z,-28.778-taper*0.767)
                elif z>0 and z<9:
                    tip.z=min(tip.z,8.301-0.761*taper)
                s.rod(branch,tip,0.0029*h,0x554537,31)
                if not (abs(x)<7 and z>31 and z<33 and abs(tip.x)<6.7 and tip.y<4.17):
                    s.put(tip.x,tip.y,tip.z,taper*1.31,taper*1.74,taper*0.92,0x5C8049,30,16,az,0.216,0.576,t)
            for b in range(5):
                var key=k+17+j*5+b
                var a=az+2.81*Float32(b)+rnd(key)
                var pitch=0.38+1.596*rnd(key+333)
                var span=h*(0.083+0.085*rnd(key+772))
                var p=branch+Vec3(sin(a)*sin(pitch),cos(pitch),cos(a)*sin(pitch))*span*0.41
                if z>30 and z<35:
                    p.z=max(p.z,31.773+span*0.603)
                elif z> -34 and z< -29:
                    p.z=min(p.z,-28.832-span*0.598)
                elif z>0 and z<9:
                    p.z=min(p.z,8.313-span*0.585)
                if abs(x)<7 and z>31 and z<33 and abs(p.x)<6.46 and p.y<3.991:
                    continue
                s.put(p.x,p.y,p.z,span*1.18,span,span,0x66884A,30,16,a,pitch,rnd(key+211)-0.5,t)

def spruce(mut s:Set,x:Float32,z:Float32,h:Float32,k:Int,lit:Bool):
    var deciduous=(abs(z-32)<3 or (h>4 and abs(x)<39 and abs(z)<35 and k%3!=0))
    if deciduous:
        aspen(s,x,z,h*1.043,k+Int(x*7+z*13))
    s.put(x,h*0.37,z,0.026*h,h*0.74,0.026*h,0x503A2C,32 if deciduous else 1,10)
    s.put(x,h*0.508,z,0.414*h,h,0.414*h,0x173B37,17,14,Float32(k),0,0,Float32(1 if deciduous else 0))
    s.put(x,0.041,z,h*0.317,0.48,h*0.316,SNOW,11,7)
    if abs(x)<42 and abs(z)<35:
        for j in range(9):
            var a=Float32(j)*2.4
            var scale=h*(0.057+0.061*rnd(j+k))
            var u=x+sin(a)*h*0.118
            var v=z+cos(a)*h*0.118
            s.put(u,0.018,v,scale,0.154+0.188*rnd(j*3+k),scale*1.37,SNOW,11,3,a)
    if abs(x)<46 and abs(z)<44:
        s.block(x,z,h*0.184,h*0.184)
    if lit:
        for j in range(97):
            var t=0.15+Float32(j)*0.0081
            var a=t*51+rnd(j+k)*0.281
            var r=(1-t)*h*(0.155+0.043*rnd(j))
            s.put(x+sin(a)*r,h*t,z+cos(a)*r,0.053,0.058,0.053,0xFFD88E,24,11)
        warm(s,x,1.072,z,1.44)

def lantern(mut s:Set,x:Float32,z:Float32):
    s.solid(x,0.531,z,0.182,1.062,0.182,CHAR,2,1)
    s.put(x,1.122,z,0.163,0.254,0.163,0xFFCC81,4,1)
    s.put(x,1.274,z,0.22,0.061,0.22,CHAR,2,1)
    s.put(x,1.326,z,0.227,0.065,0.226,SNOW,11,7)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(x,1.12+a*0.1,z,0.193,0.022,0.193,BRONZE,2,1)
        for k in [-1,1]:
            s.put(x+a*0.077,1.131,z+Float32(k)*0.077,0.014,0.243,0.014,CHAR,2)
    s.put(x,0.081,z,0.24,0.152,0.241,EBONY,2,1)
    warm(s,x,1.109,z,1.677)

def flower_border(mut s:Set,x:Float32,y:Float32,z:Float32,span:Float32,count:Int,side:Bool):
    # Clusters of alyssum, petunias and leaves rising from the same planting strip.
    for i in range(count):
        var k=i*109+Int((x+z)*41)
        var t=(rnd(k)-0.5)*span
        var w=(rnd(k+6)-0.5)*0.522
        var u=x+(w if side else t)
        var v=z+(t if side else w)
        var h=y+0.135+0.192*rnd(k+19)
        var turn=Float32(i)*2.39996
        s.put(u,y+0.106,v,0.39,0.443,0.39,0x556934,30,16,turn,0.966,0.13,0.73)
        s.put(u,y+0.139,v,0.394,0.363,0.392,0x556934,30,16,turn-1.871,0.378,0.39,0.64)
        var col=0xBC3354 if i%7<3 else 0xFCF5DA if i%7==5 else 0xDF4B7B if i%7==3 else 0xCE3E29
        if z< -6 or x>5:
            col=0xAB66C2 if i%5<2 else 0xFCF2DC if i%5==4 else 0xE44377
        s.rod(Vec3(u,y,v),Vec3(u,h,v),0.011,0x50723A,33)
        for j in range(5):
            var a=turn+Float32(j)*1.256637
            s.put(u+0.041*sin(a),h+0.031*sin(a*2),v+0.04*cos(a),0.076,0.041,0.073,col,33,11,a,-0.638)
        s.put(u,h+0.021,v,0.034,0.026,0.036,0xF5AE44,33,11)

def winter_planter(mut s:Set,x:Float32,z:Float32):
    for i in range(35):
        var t=Float32(i)
        var u=x-1.116+2.23*rnd(i+56)
        var v=z-0.268+0.536*rnd(i+433)
        var top=Vec3(u+0.17*sin(t),0.841+0.333*rnd(i),v+0.177*cos(t))
        var base=Vec3(u,0.674,v)
        s.rod(base,top,0.014,0x5E362C,1)
        for j in range(3):
            var a=t+Float32(j)*2.063
            var p=base+(top-base)*(0.42+Float32(j)*0.193)
            var q=p+Vec3(sin(a)*0.116,0.064,cos(a)*0.138)
            s.rod(p,q,0.009,0x573021,1)
            s.put(q.x,q.y,q.z,0.103,0.071,0.255,0x2C5038,26,11,a,-0.417)
            if j==2:
                s.put(q.x,q.y+0.043,q.z,0.106,0.043,0.168,SNOW,11,11,a)
                s.put(top.x,top.y,top.z,0.057,0.064,0.055,0xAF2614,2,11)

def pool(mut s:Set,x:Float32,z:Float32,w:Float32,d:Float32,spa:Bool):
    var h=Float32(0.417 if spa else 0.073)
    s.put(x,h,z,w,0.216,d,0x168494,13,0,0,0,0,Float32(1 if spa else 0))
    s.block(x,z,w+0.295,d+0.295)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(x+a*(w*0.5+0.186),h*0.5+0.105,z,0.394,h+0.241,d+0.791,0xB8A18A,3,1)
        s.put(x,h*0.5+0.105,z+a*(d*0.5+0.186),w,h+0.241,0.403,0xB8A18A,3,1)
        s.put(x+a*(w/2+0.176),h+0.239,z,0.407,0.058,d+0.781,0xD6C6AF,28,1)
        s.put(x,h+0.239,z+a*(d/2+0.176),w-0.056,0.058,0.407,0xD6C6AF,28,1)
        s.put(x,h+0.15,z+a*(d/2-0.027),w,0.117,0.035,0x376370,12)
        s.put(x+a*(w/2-0.027),h+0.15,z,0.035,0.117,d,0x376370,12)
        for k in range(4):
            var u=x+(Float32(k)-1.5)*w/4
            s.light(u,h+0.236,z+a*(d/2-0.42),0.074,0.323,0.404)
            s.put(u,h+0.153,z+a*(d/2-0.042),0.128,0.044,0.041,0xB6E5ED,4,1)
    if spa:
        return
    # Two independently recovered negative spaces. Retain the exact safety volume.
    var wall=x-w/2-0.473
    var gap=d-0.826
    s.block(wall,z,0.907,d+0.864,1.696)
    s.put(wall,SILL/2,z,0.907,SILL,d+0.864,0x967B58,3)
    s.put(wall,(1.696+HEAD)/2,z,0.907,1.696-HEAD,d+0.864,0x967B58,3)
    for side in [-1,1]:
        s.put(wall,(HEAD+SILL)/2,z+Float32(side)*(gap/2+0.4225),0.907,HEAD-SILL,0.845,0x8C7356,3)
    s.put(wall,(HEAD+SILL)/2,z+(0.5-PIER)*gap,0.907,HEAD-SILL,PIER_WIDTH*gap,0x856B54,3)
    s.put(x-w/2-0.426,1.719,z,1.07,0.14,d+0.994,SNOW,11,1)
    s.put(x-w/2-0.48,1.723,z,0.936,0.113,d+0.827,0x82735F,28,1)
    flower_border(s,x-w/2-0.379,1.769,z,d+0.596,103,True)
    s.put(x-w/2+0.092,HEAD,z,0.163,0.038,2.68,0xB6B3AA,2,1)
    for g in [-1,1]:
        var side=Float32(g)
        s.put(x-w/2+0.105,0.887,z+side*(d/2-0.27),0.261,1.534,0.477,0x947A62,3,1)
        for k in range(8):
            s.put(x+(Float32(k)-3.5)*w/8,h+0.27,z+side*(d/2+0.16),0.011,0.004,0.352,0x826F5B,0)
    # The central sheet is translucent spray in the separate Gaussian layer.
    # Keep the quartzite visible behind the falling water.
    for i in [-1,1]:
        var u=x+w*0.5-1.385+Float32(i)*0.414
        s.put(u,0.344,z+d/2+0.273,0.145,0.042,0.145,0xB4AB99,2,2)
        s.put(u,0.92,z+d/2+0.273,0.067,0.069,0.068,0xB8BBBA,2,3)
        s.rod(Vec3(u,0.265,z+d/2+0.273),Vec3(u,0.921,z+d/2+0.273),0.053,0xBABCC0)
        s.rod(Vec3(u,0.921,z+d/2+0.273),Vec3(u,0.512,z+d/2-1.496),0.059,0xBABCC0)
        s.rod(Vec3(u,0.512,z+d/2-1.496),Vec3(u,0.08,z+d/2-1.496),0.053,0xBABCC0)

def grounds(mut s:Set):
    slab(s,-0.049,0,40.041,137,21.552,0x656461,37)
    slab(s,-0.048,0,-39,137,25.105,0x656462,37)
    slab(s,-0.021,0,-28.68,84.652,4.476,0xA99883,18)
    streets(s)
    outskirts(s)
    canopy_trim(s)
    end_elevation(s,30.399,-6.393,-1,2,8.082)
    end_elevation(s,38.012,-6.393,1,2,8.082)
    s.at(0,3.2,0)
    end_elevation(s,-38.012,-6.393,-1,2,8.082)
    s.at()
    for side in [-1,1]:
        end_elevation(s,40.051*Float32(side),20,Float32(side),4,18.377)
    bicycle(s,9.023,33.212,0x8C4935)
    bicycle(s,-5.22,41.399,0x567466)
    bicycle(s,7.845,-30.338,0xB07139)
    bicycle(s,4.832,-37.762,0x70554C)
    trellis(s,-24.548,-1.454,5.767)
    trellis(s,21.864,-3.723,6.532)
    court_face(s)
    for j in [-1,1]:
        var a=Float32(j)
        slab(s,-0.052,a*50.0,1.4,20.36,55.8,0x656B75,18)
        slab(s,-0.012,a*39.03,-18.4,2.15,16.067,0xA2978B,18)
    slab(s,-0.021,0,31.643,84,4.936,0xA89A89,18)
    slab(s,-0.042,0,3.014,79.643,15.567,0xAE9881,18)
    slab(s,-0.043,-19.322,-7.662,41.181,5.723,0xAC9881,18)
    slab(s,-0.044,21.446,-7.662,36.862,5.723,0xA58D77,18)
    slab(s,-3.64,0,0,182,164,SNOW,11)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(a*23.68,0.023,34.121,31.79,0.134,0.284,0x8B806E,18)
        s.put(a*23.68,0.084,34.293,31.726,0.177,0.854,SNOW,11,7)
        for j in range(61):
            var n=Float32(j)
            var length=0.38+0.931*rnd(j+853)
            s.put(a*(8.063+n*0.519),0.055,34.305+0.113*sin(n),length,0.186+0.261*rnd(j+23),length*1.16,SNOW,11,7,n*0.73)
    pool(s,-13,4.122,11.48,6.231,False)
    pool(s,-12.76,-3.018,3.545,3.509,True)
    pool(s,-18.648,-5.467,3.546,3.5,True)
    for j in range(5):
        var z=1.544+Float32(j)*1.279
        spruce(s,-20.772,z,2.236+rnd(j)*1.716,j,False)
    for i in range(8):
        var u=-17.932+Float32(i)*1.276
        chaise(s,u,i)
    promenade_guard(s,-10.838,0.812,6.715)
    promenade_guard(s,-15.817,0.812,2.964)
    stone_fall(s,-18.732,4.122,7.042)
    ring_buoy(s,-15.391,10.121)
    for j in range(3):
        var z=1.331+Float32(j)*2.697
        s.solid(-4.277,0.452,z,0.92,0.121,0.92,0x82654D,1,2)
        s.put(-4.277,1.343,z,0.052,2.676,0.066,EBONY,2)
        s.put(-4.277,2.467,z,2.377,0.607,2.377,0xE7A01C,45,13)
        for j in range(12):
            var theta=Float32(j)*PI/6+PI/12
            s.put(-4.277+1.144*sin(theta),2.101,z+1.144*cos(theta),0.619,0.139,0.014,0xDA8911,45,0,theta)
            s.put(-4.277+1.145*sin(theta),2.043,z+1.145*cos(theta),0.619,0.018,0.017,0xF9DB95,5,0,theta)
        s.put(-4.277,2.835,z,0.096,0.204,0.096,BRONZE,2)
        for k in range(12):
            var turn=Float32(k)*PI/6
            var tip=Vec3(-4.277+sin(turn)*1.176,2.168,z+cos(turn)*1.176)
            s.rod(Vec3(-4.277,2.736,z),tip,0.024,0x513924,1)
            s.rod(Vec3(-4.277,2.749,z),tip+Vec3(0,0.062,0),0.033,0xF6CE71,5)
        cafe_set(s,-4.277,z,j)
        warm(s,-4.277,1.72,z,1.605)
    for i in range(10):
        var t=Float32(i)
        if i!=4 and i!=5:
            spruce(s,-37.8+t*8.4,32.34+0.571*sin(t),6.86+3.732*rnd(i),i,True)
            grate(s,-37.8+t*8.4,32.34+0.571*sin(t))
            leaf_litter(s,-37.8+t*8.4,32.34+0.571*sin(t),-0.016,i*3)
        spruce(s,-41.6+t*9.3,-31.48,4.14+3.77*rnd(i+8),i,False)
        grate(s,-41.6+t*9.3,-31.48)
        leaf_litter(s,-41.6+t*9.3,-31.48,-0.042,i*17)
        if i<5:
            lantern(s,-20.124+t*3.522,0.029)
            lantern(s,-0.697,1.781+t*2.051)
    for j in [-1,1]:
        var a=Float32(j)
        spruce(s,a*6.835,32.114,8.867,4+j,True)
        lantern(s,a*2.31,32.917)
        winter_planter(s,a*3.654,32.071)
        flower_border(s,a*3.654,0.657,32.05,2.532,74,False)
        shade_tree_bed(s,a*3.654,0.678,32.383,2.559,j+8)
        s.put(a*3.654,0.616,32.07,2.812,0.077,0.868,0xAB9781,28,1)
        s.put(a*3.654,0.162,32.49,2.527,0.026,0.016,0xFFBC6A,4)
        s.put(a*6.835,0.057,32.114,1.612,0.152,1.612,0x544438,3,19)
        s.put(a*6.835,0.134,32.114,1.644,0.068,1.644,0x816A4E,2,6)
        for j in range(35):
            var theta=Float32(j)*2.39996
            var rr=0.369+0.279*rnd(j+58)
            s.put(a*6.835+rr*cos(theta),0.319,32.114+rr*sin(theta),0.729,0.641,0.661,0x475F34,30,16,theta+1.54,0.561,0.08,0.623)
        warm(s,a*6.835,0.434,32.629,0.871)
        s.put(a*4.579,-0.008,34.082,6.387,0.093,0.207,0xC59944,36,1)
        s.put(a*4.579,-0.012,34.223,6.387,0.073,0.099,0x7E7463,18)
        for k in range(9):
            var u=a*(1.821+0.693*Float32(k))
            s.put(u,0.014,34.198,0.012,0.083,0.188,0x534431,1)
        for j in range(5):
            var u=a*(5.131+6.933*Float32(j))
            s.put(u,-0.038,38.14,3.442,0.008,0.092,0xA39C82,36,1)
        s.put(a*1.538,1.342,29.668,0.051,2.613,0.073,0xAC8157,2)
        s.put(a*1.747,0.399,29.955,0.396,0.831,0.393,0x483B31,28,20)
        for k in range(13):
            var ang=Float32(k)*2.396
            s.put(a*1.747+0.07*sin(ang),1.036,29.955+0.072*cos(ang),0.51,0.711,0.471,0x637439,30,16,ang,0.522+0.463*rnd(k),0.171,0.724)
        for i in range(4):
            lantern(s,a*(10.5+Float32(i)*8.31),33.364)
        for i in range(15):
            var u=Float32(i)*6.384-44.66
            if abs(u)<30.53:
                spruce(s,a*(49.651+rnd(i+13)),u,4.99+rnd(i+23)*5.221,i,False)

        for i in range(6):
            var u=Float32(i)*16.72-35.117
            grate(s,u,Float32(42.279 if j>0 else -38.187))
            leaf_litter(s,u,Float32(42.279 if j>0 else -38.187),0.033,i*13+j)
            if i%3==0:
                spruce(s,u,Float32(42.279 if j>0 else -38.187),6.12+1.787*rnd(i+4),i,False)
            else:
                aspen(s,u,Float32(42.279 if j>0 else -38.187),6.393+1.67*rnd(i+4),i+453)
                s.block(u,Float32(42.279 if j>0 else -38.187),0.527,0.534)
                s.put(u,2.143,Float32(42.279 if j>0 else -38.187),0.154,4.21,0.154,0x695949,32,10)
                s.put(u,3.921,Float32(42.279 if j>0 else -38.187),3.414,7.435,3.414,0x25372F,17,14,0,0,0,1)
    # A planted foreground on the open sides of the spas, leaving the centre walk free.
    for t in [-1,1]:
        vessel(s,-12.76+Float32(t)*2.119,-5.177,13+t)
    for k in range(4):
        var u=-20.268+Float32(k)*3.944
        s.solid(u,0.284,-8.706,3.504,0.605,0.841,0x8C745C,3,1)
        s.put(u,0.598,-8.706,3.56,0.056,0.855,0x9F8A70,28,1)
        s.put(u,0.668,-8.706,3.561,0.128,0.859,SNOW,11,7)
        flower_border(s,u,0.598,-8.706,3.219,54,False)
        shade_tree_bed(s,u,0.647,-8.431,3.191,k+15)
        for j in range(3):
            spruce(s,u+1.109*Float32(j-1),-8.675,1.215+0.69*rnd(77*j+k*15),j+k,False)
    for k in range(3):
        bench(s,7.242+Float32(k)*5.39,3.593,-1)
        vessel(s,8.593+Float32(k)*5.39,3.625,k+5)
    for k in range(6):
        var u=5.966+Float32(k)*2.978
        s.solid(u,0.169,6.015,2.988,0.391,1.84,0x7A6655,3,1)
        flower_border(s,u,0.362,5.499,2.921,42,False)
        shade_tree_bed(s,u,0.361,5.249,2.818,k+4)
        s.put(u,0.401,6.012,2.972,0.186,1.842,SNOW,11,7)
    for j in range(8):
        var x=Float32(j)*1.97-35.88
        spruce(s,x,3.446+sin(x)*1.645,5.632+rnd(j)*3.27,j,j%3==1)
        if j%3==0:
            spruce(s,20+Float32(j)*1.649,5.4*sin(x),6+rnd(j)*5.6,j,True)
    for j in range(8):
        var x=Float32(j)*2.271+5.876
        s.put(x,0.014,6.5,2.99,0.471,3.441,SNOW,11,7)
        if j%2==0:
            spruce(s,x,5.879,4.372+rnd(j+8)*1.913,j,True)
    for i in range(19):
        var u=Float32(i)*4.5-40.5
        s.put(u,0.058,43.587,5.461,0.622,2.181,SNOW,11,7)
        if abs(u-4.832)>3.041:
            s.put(u,0.061,-38.747,5.461,0.633,2.061,SNOW,11,7)

def views(mut s:Set):
    s.view(-8.27,1.69,41.02,0,3.171,30.5)
    s.view(0.553,1.591,28.02,4.11,1.302,24.224)
    s.view(-5.925,1.655,0.668,-14,1.121,5.406)
    s.view(-4.5,4.68,20,-14.5,2.89,20)
    s.view(-18.45,4.77,17.158,-18.62,4.389,12.879)
    s.view(-18.45,4.78,9.892,-9.8,3.077,-4.312)
    s.view(-3.8,4.77,-20.017,-5.205,4.318,-24.291)
    s.view(-15.07,1.643,-20.861,-12.43,1.12,-24.971)
    s.view(4.301,1.538,-3.192,12.124,1.186,-6.147)
    s.view(11.141,-1.581,-15.607,17.306,-2.13,-18.306)
    s.view(5.841,-1.61,20.175,25,-1.74,21.139)
    s.view(10.65,1.619,27.712,16.24,1.094,23.626)
    s.view(-0.351,1.643,20.15,-1.462,1.497,18.402)
    s.view(-0.442,1.619,-11.647,-1.521,1.494,-9.745)
    s.view(7.435,1.596,0.515,-11.691,2.013,5.425)
    s.view(10.852,1.655,-35.621,1.614,3.251,-25.791)

    # Low-angle interior studies. These remain walkable in either direction.
    s.view(-18.691,4.593,14.115,-16.341,4.358,13.558)
    s.view(-18.839,4.74,17.718,-20.911,4.609,17.174)
    s.view(-18.357,4.517,15.219,-20.664,4.204,13.582)
    s.view(2.638,1.216,26.196,4.335,1.033,24.105)
    # Exterior survey positions. The last two show the opposite street elevations.
    s.view(-4.087,1.584,37.426,0.629,1.721,44.918)
    s.view(-10.427,1.559,-7.608,-15.345,1.054,-2.941)
    s.view(5.942,1.608,30.272,0.91,1.484,31.836)
    s.view(7.77,1.61,-34.598,0.617,2.454,-42.222)
