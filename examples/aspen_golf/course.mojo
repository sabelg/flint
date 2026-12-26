from arrival import charging_court
from estate import Site, A, PI, FIR, OAK, INK, IVORY, BRASS, turn, rnd
from houses import planter, pendant
from recreation import court_side, practice
from std.math import cos, sin, atan2, abs
from flint.core.math import Vec3
from flint.core.serial import BlobReader

def cart(mut s:Site,x:Float32,z:Float32,a:Float32,indoors:Bool=False):
    var old=s.origin
    var yaw=s.rot
    var p=s.pos(x,0,z)
    s.origin=Vec3(p.x,old.y if indoors else s.height(p.x,p.z),p.z)
    s.rot+=a
    s.solid(0,0.424,0,1.176,0.263,2.214,FIR,2,3)
    s.put(0,0.669,-0.842,1.214,0.478,0.624,IVORY,2,3)
    s.put(0,0.687,0.271,1.115,0.224,0.802,0xCEB486,8,3)
    s.put(0,0.926,0.645,1.143,0.433,0.173,0xCEB486,8,3,0,-0.21)
    for i in [-1,1]:
        var u=Float32(i)
        s.put(u*0.411,0.736,-1.161,0.203,0.106,0.036,IVORY,7,3)
        for j in [-1,1]:
            var v=Float32(j)
            s.put(u*0.555,0.219,v*0.754,0.438,0.226,0.438,0x201F1B,0,1,0,0,PI/2)
            s.put(u*0.677,0.219,v*0.754,0.229,0.022,0.229,0x8B8981,2,1,0,0,PI/2)
            s.beam(u*0.517,0.667,v*0.726,u*0.517,1.808,v*0.662,0.042,INK,2)
    s.put(0,1.821,0,1.362,0.093,2.19,IVORY,2,3)
    s.put(0,1.258,-0.693,0.997,0.69,0.012,IVORY,4,6)
    s.put(-0.28,0.949,-0.33,0.395,0.395,0.395,INK,2,5,0,0.51)
    s.origin=old;s.rot=yaw

def cart_barn(mut s:Site):
    # Structure 11598. Its function is inferred from the service apron and the
    # public facilities study. The open vehicle bays and racking are original.
    var p=turn(-105.25,1.05,A)
    s.lot(p.x,p.z,39.1,14.5,A+PI,-0.74)
    s.floor_at(0,0,0,39.1,9.9,0x999A8E,3)
    s.solid(0,1.834,-4.9,39.1,3.668,0.161,0xA59985,5)
    s.put(0,3.708,0,40.051,0.199,10.58,0x9C9D93,6,0,0,-0.023)
    s.put(0,3.239,4.904,39.12,0.742,0.196,0x7A5037,5)
    for side in [-1,1]:
        var t=Float32(side)
        s.solid(t*19.472,1.822,0,0.153,3.644,9.774,0x7A5037,5)
        s.put(t*18.926,0.621,0,0.77,1.242,7.487,0x596053,2)
        s.put(t*18.926,1.274,0,0.988,0.098,7.511,OAK,1)
    for j in range(10):
        var u=Float32(j)*4.306-19.378
        s.solid(u,1.617,4.873,0.212,3.234,0.235,0x543F32,1)
        s.put(u,3.374,0,0.237,0.296,9.931,0x5D5A51,2)
        s.put(u,3.173,-0.383,0.165,0.074,2.307,0xFFF6D3,7)
        if j==9:continue
        if j%2:
            for k in range(11):
                var t=Float32(k)
                s.put(u+2.153,0.134+t*0.257,4.876,4.105,0.252,0.114,0x9B9990,2)
            s.volume(u+2.153,1.414,4.876,4.105,2.823,0.131)
        else:
            s.put(u+2.153,2.978,2.733,4.061,0.096,4.152,0x817A70,2)
    for i in range(19):
        if i==9:continue
        var x=Float32(i-9)*1.889
        cart(s,x,-2.966,PI,True)
        if i%2 and i!=7 and i!=11:cart(s,x,2.518,PI,True)
        s.put(x,1.538,-4.746,0.339,0.591,0.171,0x596C6C,2,3)
        s.put(x,1.587,-4.646,0.183,0.046,0.041,0x95CE82,2)
    s.put(0,3.223,5.032,3.02,0.591,0.045,FIR,9,6,0,0,0,12)
    s.view(6,2,0,1.67,6.238,0,-0.075)
    s.view(0,29,-3.383,1.62,0.472,1.468,-0.084)

def pavilion(mut s:Site,n:Int,x:Float32,z:Float32,w:Float32,d:Float32,a:Float32):
    s.lot(x,z,w+2,d+2,a)
    s.floor_at(0,0,0,w,d,0xBC9564)
    s.solid(0,1.46,-d/2,w,2.92,0.155,0x825038,5)
    for i in [-1,1]:
        var u=Float32(i)
        s.solid(u*w/2,1.46,0,0.139,2.92,d,0x825038,5)
        s.solid(u*(w+2.06)/4,1.46,d/2,(w-2.06)/2,2.92,0.15,0x825038,5)
        s.put(0,3.228,u*d/4,w+1.33,0.232,d*0.528+1.034,0x484844,6,0,0,u*0.23)
        s.put(u*(w/2-0.653),0.456,0,0.72,0.919,d*0.754,OAK,1)
    s.put(0,2.934,0,w,0.15,d,0xB69B7F,1)
    s.put(0,2.59,d/2,2.07,0.66,0.19,FIR,9,6,0,0,0,Float32(n+10))
    pendant(s,0,2.838,0)
    if n==3:
        for i in [-1,1]:
            s.put(Float32(i)*w*0.208,1.561,-d*0.5+0.093,0.287*w,1.202,0.036,IVORY,14,0,0,0,0,Float32(n+i))
            planter(s,Float32(i)*(w/2-1.476),0,-d/2+0.977,0.59)
        s.solid(0,0.531,-d/2+1.622,w*0.465,1.062,0.728,OAK,1,3)
    else:
        for j in range(3):
            s.put(Float32(j-1)*0.82,0.916,-d/2+0.156,0.705,1.823,0.218,0x637971,2)
            s.put(Float32(j-1)*0.82+0.226,0.965,-d/2+0.295,0.036,0.219,0.065,IVORY,2)
    s.view(6,n,0,1.6,d/2+1.35,0,0)

def grounds(mut s:Site,mut r:BlobReader) raises:
    for i in range(6):
        var z=Float32(24.47 if i<3 else (67.19 if i==5 else 64.28))
        var x=Float32(i%3)*18.28-116
        if i==2:
            x= -71.7
            z=21.71
        var p=turn(x,z,A)
        s.lot(p.x,p.z,17.96,33,A,-0.726)
        s.floor_at(0,0,0,17.96,33,0x626F69,0)
        s.put(0,0.012,0,10.97,0.022,23.77,0x697670,36)
        for j in [-1,1]:
            var u=Float32(j)
            for w in [Float32(4.115),Float32(5.485)]:s.put(w*u,0.028,0,0.063,0.017,23.77,IVORY)
            s.put(0,0.028,u*11.885,10.97,0.017,0.067,IVORY)
            s.put(0,0.028,u*6.4,8.23,0.017,0.067,IVORY)
            s.put(u*6.39,0.52,0,0.099,1.05,0.099,INK,2,1)
            s.solid(0,1.74,u*16.46,17.94,3.48,0.067,INK,16,6)
            for v in [-1,1]:
                s.solid(u*8.96,1.74,Float32(v)*8.95,15.1,3.48,0.045,INK,16,6,PI/2)
        for t in [-1,1]:
            for j in range(7):
                s.put(Float32(t)*8.961,1.751,Float32(j-3)*5.486,0.086,3.504,0.086,FIR,2,1)
            for j in range(5):
                s.put(Float32(j-2)*4.486,1.751,Float32(t)*16.46,0.082,3.51,0.082,FIR,2,1)
            s.put(0,3.5,Float32(t)*16.46,17.968,0.076,0.076,FIR,2)
        s.put(0,0.029,0,0.055,0.017,12.8,IVORY)
        s.solid(0,0.469,0,12.74,0.94,0.046,INK,16,6)
        s.put(0,0.958,0,12.74,0.065,0.048,IVORY)
        s.view(7,i+1,0,1.6,13.462,0,-0.085)
        # Center straps and fabric wind breaks stop short of the side gates.
        s.put(0,0.475,0,0.064,0.966,0.065,IVORY,8)
        for j in [-1,1]:
            var t=Float32(j)
            s.put(0,1.205,t*16.425,17.74,2.237,0.029,0x192E2B,8,6)
            for k in [-1,1]:
                s.put(t*8.932,1.203,Float32(k)*9.516,13.585,2.214,0.034,0x203833,8,6,PI/2)
                s.put(t*6.856,0.039,Float32(k)*0.34,0.074,0.074,0.074,0xD1E462,0,2)
    court_side(s)
    cart_barn(s)
    pavilion(s,3,27.56,101.59,13.41,13.17,A)
    pavilion(s,4,698,480,5.1,4.1,0.34)
    pavilion(s,5,654,233,4.3,3.93,0.31)
    pavilion(s,6,104,-303,3.3,2.82,A)
    pavilion(s,7,341,-316,4.67,4.33,A)
    pavilion(s,8,278.8,52.4,6.92,6.84,0.32)
    s.rot=A;s.origin=Vec3()
    # Leave turning gaps between small groups of rental carts.
    for j in range(10):
        var bay=Float32(j//3)
        cart(s,-19.18-Float32(j)*1.82-bay*1.19,-2.79+sin(bay)*0.85,0.09+bay*0.143)
    for j in range(4):
        var x= -18.86-Float32(j)*6.624
        var p=turn(x,-7.86,A)
        var y=s.height(p.x,p.z)
        var h=8.91+rnd(j+47)*3.71
        s.put(x,y+h*0.48,-7.86,h*0.86,h,0.019,IVORY,10,6,rnd(j+72)*6,0,0,0)
        s.put(x,y+1.31,-7.86,0.347,2.81,0.322,0x705338,1,1)
        s.put(x,y+0.067,-7.86,2.84,0.185,2.21,0x896F58,3,3)
        for k in range(13):
            var f=Float32(k)*2.4
            s.put(x+cos(f)*1.07,y+0.43,-7.86+sin(f)*0.85,0.926,0.892,0.012,FIR,10,6,f,0,0,Float32(3+k%3))

    for j in range(6):
        var x= -45.4+Float32(j)*5.6
        var pp=turn(x,19,A)
        var h=s.height(pp.x,pp.z)
        s.put(x,h+0.43,19,1.875,0.631,4.47,0x4F5F61 if j%2 else 0xD2CFBF,2,3)
        s.put(x,h+0.913,19.08,1.69,0.746,2.748,0x2D4144,2,3)
        s.put(x,h+1.302,19.08,1.638,0.118,2.457,0xB7B8B4 if j%2 else IVORY,2,3)
        s.volume(x,h+0.562,19,1.9,1.42,4.47)
        for iz in [-1,1]:
            for ix in [-1,1]:
                s.put(x+Float32(ix)*0.864,h+0.321,19+Float32(iz)*1.389,0.644,0.231,0.644,INK,0,1,0,0,PI/2)
                s.put(x+Float32(ix)*0.992,h+0.321,19+Float32(iz)*1.389,0.407,0.026,0.407,0x999A97,2,1,0,0,PI/2)
    practice(s)
    for j in range(3):
        for i in range(24):
            var x=Float32(i)*3.52-47.5
            var z=Float32(j)*17.55+21
            if abs(x-8.31)<9 and abs(z-33.61)<9:continue
            var p=turn(x,z,A)
            s.put(x,s.height(p.x,p.z)+0.04,z,0.087,0.075,5.623,IVORY)
    s.rot=0;s.origin=Vec3()
    charging_court(s)
    if r.u32()!=18:raise Error("holes")
    for i in range(18):
        var x=r.f32();var z=r.f32();var u=r.f32();var v=r.f32()
        var lx=r.f32();var lz=r.f32()
        var gx=r.f32();var gz=r.f32();var par=r.f32();var yards=r.f32()
        var y=s.height(x,z);var gy=s.height(gx,gz)
        var angle=atan2(u-x,z-v)
        # The first survey segment points to the dogleg, past the tree line.
        if i==10:angle-=0.206
        s.view(1,i+1,x,y+1.654,z,angle,-0.079,par*1000+yards)
        # The pin, inbound camera and fairway flyover follow different survey legs.
        var inbound=atan2(gx-lx,lz-gz)
        var dx=sin(inbound);var dz= -cos(inbound)
        var tx=gx-4.8*dx;var tz=gz-4.8*dz
        s.view(2,i+1,tx,s.height(tx,tz)+1.61,tz,inbound,-0.146,par*1000+yards)
        var fx=x-20*sin(angle);var fz=z+20*cos(angle)
        s.view(9,i+1,fx,s.height(fx,fz)+32,fz,angle,-0.241,par*1000+yards)
        var ax=gx-77*dx;var az=gz-77*dz
        var ay=max(s.height(ax,az),gy)+18.5
        s.view(10,i+1,ax,ay,az,inbound,-atan2(ay-gy,Float32(77)),par*1000+yards)
        s.put(gx,gy+1.18,gz,0.041,2.364,0.041,IVORY,2,1)
        s.put(gx,gy+2.38,gz,0.078,0.078,0.078,BRASS,2,2)
        s.put(gx+0.332,gy+2.124,gz,0.668,0.457,0.03,0xC93220 if i%3 else 0xF7C242,13,6)
        s.put(gx,gy+0.015,gz,0.17,0.04,0.17,INK,2,1)
        var o=turn(-3.87,-2.62,angle)
        var h=s.height(x+o.x,z+o.z)
        for side in [-1,1]:
            var peg=turn(Float32(side)*0.494,0,angle)
            s.put(x+o.x+peg.x,h+0.568,z+o.z+peg.z,0.098,1.448,0.098,OAK,1,0,angle)
            s.put(x+o.x+peg.x,h+1.326,z+o.z+peg.z,0.126,0.082,0.126,BRASS,2,3,angle)
        s.put(x+o.x,h+0.966,z+o.z,1.153,0.594,0.137,OAK,1,3,angle)
        var face=turn(0,0.078,angle)
        s.put(x+o.x+face.x,h+0.966,z+o.z+face.z,1.098,0.532,0.015,FIR,9,6,angle,0,0,Float32(i+20))
    if r.u32()!=66:raise Error("course tee pairs")
    var inks:List[Int]=[0x242424,0x3D647A,0xE7E3D2,0xA3312B]
    for _ in range(66):
        var x=r.f32();var z=r.f32();var a=r.f32();var width=r.f32();var rank=Int(r.f32())
        for q in [-1,1]:
            var t=turn(Float32(q)*width,0,a)
            var y=s.height(x+t.x,z+t.z)
            s.put(x+t.x,y+0.094,z+t.z,0.219,0.198,0.219,inks[rank],0,2)
            s.put(x+t.x,y+0.032,z+t.z,0.187,0.072,0.187,0x6D5131,1,1)
    var trees=Int(r.u32())
    for i in range(trees):
        var x=r.f32();var z=r.f32();var h=r.f32();var k=r.f32()
        var p=turn(x,z,-A)
        if abs(p.x-8.31)<7.4 and abs(p.z-33.61)<6.3:continue
        if (p.x> -20 and p.x<26 and p.z> -24 and p.z<13) or (p.x>73 and p.x<348 and p.z> -25 and p.z<56):
            continue
        if p.x > -126 and p.x < -59 and p.z > -6 and p.z < 83:continue
        var y=s.height(x,z)
        h*=0.907+0.18*rnd(i+577)
        var w=h*(Float32(0.737 if k==0 else 0.457)+0.236*rnd(i))
        s.put(x,y+h*0.493-0.141,z,w,h,0.016,IVORY,10,6,rnd(i+14)*6,0,0,k)
        s.put(x,y+h*0.089-0.183,z,min(h*0.017,Float32(0.39)),h*0.201,min(h*0.017,Float32(0.39)),0xCCCCAD if k==2 else 0x574536,1,1)
        if h>5:s.volume(x,y+1.53,z,h*0.034,3.14,h*0.034)
    for _ in range(Int(r.u32())*4):s.water.append(r.f32())
    for i in range(Int(r.u32())):
        var x=r.f32();var z=r.f32();var y=r.f32()
        var creek=x>73 and x<103 and z> -70 and z<0
        var group=0.5+0.5*sin(0.61*x+0.233*z+sin(z*0.65))
        var size=0.221+group*group*1.311+rnd(i)*0.38
        if creek:size*=0.663
        if group>0.15 or creek:
            var shade=0xA19782 if creek else (0xCDBDA4 if i%4<2 else (0xDAC9B2 if i%4==2 else 0x998D7B))
            s.put(x,y-0.17*size,z,size*1.325,size*0.957,size*0.936,shade,3,2,rnd(i+121)*6,rnd(i+55)*0.46,0.19)
            if group>0.771:
                s.put(x+0.483,y-0.123,z-0.33,size*0.816,size*0.682,size*0.659,0x857D6C,3,2,rnd(i+62)*6,0.24,-0.31)
        if (i%3!=2 and group<0.813) or creek:
            tuft(s,x+0.29,z+0.19,0.36+0.83*rnd(i+122),2 if i%4 else 0,i)
        if i%3==2:
            for j in range(4):
                var f=rnd(i*7+j)
                s.put(x+f*0.62,y+0.256,z+0.18,0.066,0.389+f*0.68,0.049,0x909548,0,4,f*6,0.366)
    for i in range(Int(r.u32())):
        var x=r.f32();var z=r.f32();var y=r.f32();var h=r.f32()
        s.put(x,y+h*0.394,z,h*(0.586+0.55*rnd(i)),h,0.013,0xB7C6CC,10,6,rnd(i+43)*6,0,0,Float32(0 if i%4==0 else 1))
    if r.failed or r.remaining()!=0:raise Error("bad survey")
    s.view(0,0,64.48,s.height(64.48,9.8)+1.68,9.8,-1.445,0.04)
    s.view(0,9,122,s.height(122,93)+1.65,93,2.57,0.095)
    s.view(0,10,251.89,s.height(251.89,191.34)+1.65,191.34,0.226,0.059)
    s.view(0,11,350,384,597,-0.28,-0.75)
    s.view(0,12,108.35,s.height(108.35,-65.18)+14,-65.18,-2.32,-0.22)
    s.view(0,13,91.6,s.height(91.6,-26.82)+1.66,-26.82,-1.284,-0.198)
    s.view(0,14,39.27,s.height(39.27,7.3)+1.68,7.3,-1.753,0.11)

def tuft(mut s:Site,x:Float32,z:Float32,sz:Float32,k:Int,j:Int):
    var w=sz*(0.706+0.459*rnd(j))
    s.put(x,s.height(x,z)+sz*0.448-0.064,z,w,sz,0.041,IVORY,10,6,6.283*rnd(j+75),0,0,Float32(3+k))

def play_garden(mut s:Site):
    # The courtyard play structure is visible in the architect's photographs.
    # Its precise location, tube path and landscape are original.
    var center=turn(309.6,20.18,A)
    s.lot(center.x,center.z,10.1,11.67,A)
    s.put(0,-0.142,0.87,8.952,0.093,8.89,0xB0926B,23,3)
    s.put(0,0,0,1,1,1,0x28755B,2,7)
    s.volume(0,1.303,2.31,0.828,2.51,3.93)
    s.put(0,1.727,0,1.933,0.145,1.695,OAK,1,3)
    s.volume(0,1.727,0.127,1.933,0.145,1.364)
    for i in [-1,1]:
        var q=Float32(i)
        for k in [-1,1]:
            s.solid(0.822*q,1.844,Float32(k)*0.713,0.134,3.902,0.142,0x654D38,1,1)
        s.put(q*0.537,3.899,0,1.349,0.114,2.421,0x2A604C,6,0,0,0,-q*0.528)
        s.put(q*0.838,2.696,0,0.083,0.088,1.49,0xD7AB65,1)
        s.put(0.633*q,2.354,0.736,0.368,1.169,0.105,FIR,2)
        for k in range(8):
            s.put(q*0.838,2.22,Float32(k)*0.168-0.585,0.041,0.869,0.041,0xBA8556,2,1)
        s.beam(q*0.529,-0.1,-2.78,q*0.529,1.805,-0.752,0.165,OAK)
        s.beam(q*0.529,0.746,-2.78,q*0.529,2.653,-0.752,0.061,FIR,2,1)
        for k in range(3):
            var u=Float32(k)*0.5
            s.put(q*0.529,0.339+u*1.905,-2.78+u*2.028,0.049,0.906,0.053,FIR,2,1)
    for j in range(9):
        var f=Float32(j+1)/9
        s.put(0,f*1.905-0.154,-2.888+f*2.028,1.089,0.117,0.249,0xAC8055,1)
    # Walking ramp below the timber steps. Keep the slide entrance guarded.
    s.volume(0,-0.14,-1.766,2.028,1.94,1.021,2,PI/2)
    s.volume(0,1.8,0,1.775,0,1.653,1)
    for q in [-1,1]:
        s.volume(Float32(q)*0.827,2.29,0,0.127,1.071,1.56)
    for j in range(32):
        var a=Float32(j)*0.156+0.659
        var x=4.39*cos(a)
        var z=4.217*sin(a)+0.76
        if z>3.4 or (x>2.9 and z>0):continue
        var r=0.49+rnd(j+179)*0.455
        s.put(x,0.011,z,1.227*r,0.943*r,0.924*r,0xA68B6C if j%2 else 0xBB9C81,3,3,a,0.16,0.24)
        for k in range(4):
            var pos=s.pos(x+rnd(j*4+k)-0.5,0,z+rnd(j*6+k)-0.558)
            s.put(x+rnd(j*4+k)-0.5,s.height(pos.x,pos.z)-s.origin.y+0.435,z+rnd(j*6+k)-0.558,0.729,1.15,0.01,IVORY,10,6,a,0,0,Float32(3+k%3))
    s.view(0,16,5.752,1.61,7.53,-0.706,0.015)
    s.origin=Vec3()
    s.rot=0

def landscape(mut s:Site):
    play_garden(s)
    # Mixed borders and rock gardens. Leave entry axes and gallery stairs open.
    for i in range(480):
        var q=Float32(1 if i%2 else -1)
        var p=turn((3.77+12.26*rnd(i))*Float32(1 if i%3 else -1),q*(10.34+1.867*rnd(i+80)),A)
        tuft(s,p.x,p.z,0.31+rnd(i+75)*0.887,i%3,i)
    for i in range(160):
        var p=turn(26.62+2.43*rnd(i),rnd(i+510)*16-9.23,A)
        tuft(s,p.x,p.z,0.37+rnd(i+95)*0.979,i%3,i)
    # Raised stone edge on the pond side of the dining terrace.
    for i in range(46):
        var f=Float32(i)/45
        var x=24.83+3.137*sin(f*PI)
        var z= -7.92+14.98*f
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        var size=0.582+0.749*rnd(i+332)
        s.put(p.x,y+0.083,p.z,size*1.218,size*0.81,size,0xA58772 if i%2 else 0xB6A899,3,2,f*37,0.25,0.175)
        tuft(s,p.x+0.16,p.z+0.64,0.55+rnd(i+231)*0.57,i%3,i+940)
    for i in range(2):
        var p=turn(23.24+Float32(i)*3.83,Float32(11.36 if i==0 else 13.55),A)
        var h=7.7+4.34*rnd(i+45)
        s.put(p.x,s.height(p.x,p.z)+h*0.48,p.z,h*0.624,h,0.012,IVORY,10,6,rnd(i+22)*6,0,0,1)
    # Benches, paving and larch screens on the arrival side.
    for k in range(6):
        var p=turn(-32+Float32(k)*10.5,72.5,A)
        var y=s.height(p.x,p.z)
        for t in [-1,1]:
            var f=turn(Float32(t)*0.71,0,A)
            s.put(p.x+f.x,y+0.23,p.z+f.z,0.086,0.52,0.485,INK,2,0,A)
        s.put(p.x,y+0.534,p.z,2.054,0.108,0.552,OAK,1,3,A)
    for i in range(19):
        var x=84+Float32(i)*9
        if x>110 and x<149:continue
        var p=turn(x,Float32(13.8 if i%2 else 23.1),A)
        var y=s.height(p.x,p.z)
        var h=6.4+rnd(i)*4.34
        s.put(p.x,y+h*0.49-0.17,p.z,h*0.612,h,0.012,IVORY,10,6,rnd(i+25)*6,0,0,Float32(0 if i%4==0 else 2))
        s.put(p.x,y+0.178,p.z,4.597,0.452,2.67,0x897968,3,3,A)
        s.volume(p.x,y+0.22,p.z,4.61,0.454,2.681,0,A)
        for j in range(28):
            var m=i*28+j
            var u=p+turn(rnd(m)*3.998-2,rnd(m+556)*2.17-1.082,A)
            tuft(s,u.x,u.z,0.849+0.895*rnd(m+172),j%3,m)
    for i in range(35):
        var p=turn(70+Float32(i)*8.25,-27.2-rnd(i+55)*2.7,A)
        var h=5+9*rnd(i+60)
        s.put(p.x,s.height(p.x,p.z)+h*0.49-0.14,p.z,h*0.715,h,0.012,IVORY,10,6,rnd(i+29)*6,0,0,Float32(i%3))
    for j in range(2):
        for i in range(14):
            var p=turn(91.5+Float32(i)*11.85,Float32(14.9 if j==0 else 25.5),A)
            var y=s.height(p.x,p.z)
            s.put(p.x,y+1.532,p.z,0.097,3.17,0.097,INK,2,1)
            s.put(p.x,y+3.19,p.z,0.327,0.572,0.327,0xFCD597,7,1)
            s.put(p.x,y+3.54,p.z,0.553,0.25,0.553,INK,2,4)
    for i in range(360):
        var p=turn(84+Float32(i)*0.717,26.862+rnd(i+53)*0.95,A)
        tuft(s,p.x,p.z,0.37+rnd(i)*0.758,i%3,i)

    # Rough grass along the sill and irregular planting strips around the green.
    for j in range(136):
        var u=Float32(j)*0.22
        var p=turn(30.54+1.96*sin(u*0.46)+rnd(j)*1.27,u-17.49,A)
        if u>10 and u<16:continue
        tuft(s,p.x,p.z,0.32+rnd(j+193)*0.627,2 if j%5 else 0,j)
        if j%5==0:s.put(p.x,s.height(p.x,p.z)+0.094,p.z,1.116,0.612,0.741,0xA38D7A,3,2,u,0.232,0.16)
    for k in range(2):
        for i in range(58):
            var f=Float32(i)/57
            var u=Float32(4.86+f*9.84 if k==1 else -5.23-f*9.27)
            var v=9.58+0.707*sin(f*6.4)+rnd(15+i)*0.786
            var p=turn(u,v,0.782959)
            var x=261.683+p.x
            var z=172.755+p.z
            tuft(s,x,z,0.537+rnd(i+176)*0.923,i%3,i+830)
            if i%6==0:s.put(x,s.height(x,z)+0.131,z,0.861,0.602,0.701,0xA97763,3,2,f*31,-0.186,0.19)
    # Courtyard pocket gardens follow the curve of the Truscott paths.
    for j in range(4):
        var x=Float32(247.6 if j==0 else (234.2 if j==1 else (225.1 if j==2 else 256.61)))
        var z=Float32(183.74 if j==0 else (181.34 if j==1 else (191.42 if j==2 else 186.59)))
        var a=Float32(1.917 if j==3 else (0.484 if j%2 else -0.639))
        s.origin=Vec3(x,s.height(x,z),z)
        s.rot=a
        for k in range(5):
            var u=Float32(k)
            s.put(0,0.445,u*0.087-0.164,1.947,0.047,0.078,0xAE8B58,1)
            s.put(0,0.58+u*0.086,0.219+u*0.015,1.948,0.076,0.037,0xCEAF80,1,0,0,-0.144)
        for t in [-1,1]:
            var u=Float32(t)
            for k in [-1,1]:s.put(0.738*u,0.219,0.176*Float32(k),0.057,0.449,0.058,0x45504A,2)
            s.put(0.738*u,0.662,0.273,0.045,0.662,0.046,0x424B41,2,0,0,0.14)
        s.volume(0,0.433,0,1.91,0.871,0.48)
        s.origin=Vec3()
        s.rot=0
        for i in range(29):
            var f=Float32(i+j*31)
            var p=turn(0.155*Float32(i)-2.21,1.265+rnd(i+j*64)*1.264,a)
            var u=x+p.x
            var v=z+p.z
            tuft(s,u,v,0.612+0.763*rnd(i+42+j),i%3,i+j*31)
            if i%4==0:
                s.put(u,s.height(u,v)+0.09,v-0.493,0.842,0.564,0.69,0xA5876E,3,2,f,0.281,-0.189)
        if j==0 or j==2:
            var p=turn(1.67,1.4,a)
            s.put(x+p.x,s.height(x+p.x,z+p.z)+3.577,z+p.z,5.716,7.578,0.01,IVORY,10,6,a,0,0,0)
