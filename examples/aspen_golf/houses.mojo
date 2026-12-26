"""Original, walkable apartment plans in the measured Truscott envelopes."""
from flint.core.math import Vec3
from estate import Site, turn, A, PI, rnd, OAK, IVORY, CEDAR, INK, BRASS, FIR
from std.math import sin, cos, abs

comptime STEP=Float32(3.08)

def window(mut s:Site,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,col:Int=IVORY):
    s.put(x,y,z,w,h,0.027,0x8CAFAE,4,6)
    s.volume(x,y,z,w,h,0.11)
    for i in [-1,1]:
        var t=Float32(i)
        s.put(x+t*w/2,y,z,0.082,h+0.14,0.21,col,2)
        s.put(x,y+t*h/2,z,w+0.16,0.09,0.24,col,2)
    s.put(x,y,z,0.047,h,0.12,col,2)
    s.put(x,y+h*0.222,z,w,0.041,0.12,col,2)

def pendant(mut s:Site,x:Float32,y:Float32,z:Float32,h:Float32=0.42):
    s.put(x,y-h/2,z,0.023,h,0.023,INK,2,1)
    s.put(x,y-h,z,0.39,0.19,0.39,BRASS,2,4)
    s.put(x,y-h-0.083,z,0.22,0.15,0.22,0xFFDB90,7,2)

def chair(mut s:Site,x:Float32,y:Float32,z:Float32,a:Float32,c:Int):
    var p=turn(0,0.218,a)
    s.put(x,y+0.457,z,0.49,0.099,0.49,c,8,3,a)
    s.put(x+p.x,y+0.74,z+p.z,0.46,0.44,0.069,c,1,3,a)
    for i in [-1,1]:
        for j in [-1,1]:
            p=turn(Float32(i)*0.183,Float32(j)*0.183,a)
            s.put(x+p.x,y+0.219,z+p.z,0.042,0.438,0.042,INK,2,0,a)

def planter(mut s:Site,x:Float32,y:Float32,z:Float32,r:Float32):
    s.put(x,y+r*0.44,z,r,r*0.88,r,0xA05332,0,1)
    s.put(x,y+r*0.86,z,r*1.1,r*0.16,r*1.1,0xB36139,0,1)
    for i in range(13):
        var a=Float32(i)*2.4
        var f=r*(0.23+0.18*cos(a*3))
        s.put(x+f*sin(a),y+1.1*r,z+f*cos(a),r*0.37,r*(0.95+0.4*sin(a*3)),r*0.15,0x788648 if i%2 else 0x395733,0,2,-a,0.8+cos(a)*0.5)

def apartment(mut s:Site,x:Float32,y:Float32,w:Float32,d:Float32,tone:Int,group:Int):
    s.homes+=1
    var n=s.homes
    var a=x-w*0.5
    var z=d*0.5
    var side=Float32(1 if n%2 else -1)
    var palette:List[Int]=[0xAD6344,0x7E958B,0x9D834F,0x4A666C,0x7B5642,0x7E7C45,0x516477,0x925353]
    var accent=palette[(n*7+n//5)%8]
    var wood=OAK if n%3 else 0x684532
    var edge=Float32(0.64)
    var strip=Float32(w*0.5-edge)
    s.solid(a,y+1.44,0,0.14,2.88,d,IVORY)
    for j in [-1,1]:
        var wx=x+Float32(j)*(0.64+strip/2)
        if j==Int(side):
            s.solid(wx,y+0.548,z,strip,1.096,0.16,tone,5)
            s.solid(wx,y+2.658,z,strip,0.444,0.16,tone,5)
            var width=min(strip*0.72,Float32(2.17))
            for m in [-1,1]:
                s.solid(wx+Float32(m)*(strip+width)*0.25,y+1.766,z,(strip-width)*0.5,1.346,0.16,tone,5)
            window(s,wx,y+1.766,z,width,1.346)
        else:
            s.solid(wx,y+1.44,z,strip,2.88,0.16,tone,5)
        s.put(x+Float32(j)*0.66,y+1.16,z+0.012,0.094,2.32,0.25,IVORY,1)
    s.solid(x,y+2.62,z,1.28,0.54,0.16,tone,5)
    s.put(x,y+1.15,z-0.101,1.235,2.30,0.065,wood,15)
    s.put(x-side*0.964,y+1.64,z+0.107,0.465,0.225,0.02,INK,9,6,0,0,0,Float32(n+40))
    s.put(x-side*0.964,y+2.11,z+0.152,0.13,0.245,0.14,0xFFDE9F,7,1)
    var ww=w*0.56
    s.solid(x,y+0.384,-z,w,0.768,0.17,tone,5)
    s.solid(x,y+2.645,-z,w,0.49,0.17,tone,5)
    for j in [-1,1]:
        s.solid(x+Float32(j)*(ww+w)/4,y+1.584,-z,(w-ww)/2,1.64,0.17,tone,5)
        s.put(x+Float32(j)*ww*0.475,y+1.54,0.21-z,0.22,2.37,0.19,IVORY,8,3)
    window(s,x,y+1.58,-z,ww,1.63)
    # Sill, recessed curtain track and a gathered Roman shade of varying drop.
    s.put(x,y+0.768,0.108-z,ww+0.237,0.064,0.292,wood,1,3)
    s.put(x,y+2.583,0.222-z,ww+0.496,0.055,0.061,BRASS,2,1,0,0,PI/2)
    for k in range(3+n%5):
        var drop=Float32(k)*0.056
        s.put(x,y+2.379-drop,0.152-z,ww-0.139,0.067,0.061,0xC9B598 if n%3 else 0xB6B39C,8,3,0,0.31)
    # A clear central aisle connects the entrance, sitting area and rear window.
    s.put(x,y+0.012,-0.48,w*0.66,0.022,d*0.37,accent,19,0,0,0,0,Float32(n%4))
    var bed=x-side*(w*0.5-0.97)
    s.put(bed,y+0.47,0.308-z,1.685,0.891,0.101,wood,1,3)
    s.solid(bed,y+0.245,1.52-z,1.58,0.49,2.15,wood,1,3)
    s.put(bed,y+0.56,1.52-z,1.61,0.24,2.15,0xEFE8D6,8,3)
    s.put(bed,y+0.695,2.24-z,1.66,0.11,0.724,accent,8,3)
    for j in [-1,1]:
        s.put(bed+Float32(j)*0.382,y+0.744,0.803-z,0.714,0.213,0.435,IVORY,8,2,0,-0.27)
    # Linen, folded throw and reading ledge. All details stay outside the aisle.
    for k in range(4):
        s.put(bed,y+0.758,2.025+Float32(k)*0.058-z,1.638,0.014,0.021,IVORY,8)
    for k in range(5):
        var u=Float32(k)
        s.put(x+side*(w/2-0.768),y+1.719,2.296-z+u*0.067,0.117,0.177+0.052*rnd(n+k),0.051,accent if k%2==0 else wood,8)
    s.put(x+side*(w/2-0.651),y+1.604,2.394-z,0.412,0.063,0.855,wood,1)
    for k in [-1,1]:
        var u=Float32(k)
        for l in range(4):
            var t=Float32(l)
            s.put(x+u*(ww*0.466-t*0.048),y+1.537,0.281-z+0.033*sin(t*2.39),0.072,2.368,0.1,0xE1D7C4 if l%2 else IVORY,8)
    var counter=x+side*(w/2-0.415)
    s.solid(counter,y+0.46,-z+1.74,0.645,0.92,2.95,wood,1)
    s.put(counter,y+0.943,-z+1.74,0.728,0.067,3.03,0xD3C4AC,3)
    s.put(counter,y+0.983,-z+1.08,0.5,0.025,0.63,INK,2)
    # Bent metal faucet with a side lever and inset steel basin.
    s.put(counter,y+0.998,-z+1.08,0.465,0.024,0.584,0x777D78,2,3)
    s.put(counter,y+1.015,-z+1.08,0.415,0.014,0.534,0x435356,2,3)
    s.put(counter+side*0.257,y+1.138,1.08-z,0.031,0.356,0.031,0xCCCCC3,2,1)
    s.beam(counter+side*0.262,y+1.308,1.08-z,counter+side*0.027,y+1.308,1.08-z,0.031,0xCCCCC3,2,1)
    s.put(counter+side*0.042,y+1.267,1.08-z,0.035,0.111,0.035,0xABAD9F,2,1)
    s.put(counter+side*0.24,y+1.044,0.891-z,0.031,0.137,0.031,0xB6B9AE,2,1)
    for k in range(5):
        var cz=Float32(k)*0.564-z+0.62
        s.put(counter-side*0.134,y+2.07,cz,0.37,0.738,0.545,wood,1)
        s.put(counter-side*0.343,y+0.73,cz,0.049,0.035,0.28,BRASS,2)
    var bath=x-side*(w/2-0.925)
    s.solid(bath,y+1.41,z-2.20,1.77,2.82,0.12,0xC3B090)
    s.solid(bath+side*0.835,y+1.41,z-1.685,0.105,2.82,0.98,0xC3B090)
    s.put(bath-side*0.26,y+0.28,z-1.71,0.58,0.55,0.77,IVORY,0,2)
    s.put(bath-side*0.50,y+0.49,z-0.52,0.53,0.98,0.69,wood,1)
    s.put(bath-side*0.44,y+1,z-0.52,0.55,0.18,0.53,IVORY,0,2)
    var sx=x+side*(w/2-0.62)
    s.solid(sx,y+0.268,z-1.69,0.89,0.515,2.041,accent,8,3)
    s.put(sx+0.386*side,y+0.715,z-1.69,0.195,0.605,2.05,accent,8,3)
    for i in [-1,1]:
        s.put(sx,y+0.542,z-1.69+Float32(i)*0.924,0.935,0.38,0.204,accent,8,3)
    s.put(sx+side*0.502,y+1.73,z-1.69,1.34,0.89,0.049,accent,14,0,PI/2,0,0,Float32(n))
    pendant(s,x,y+2.87,-0.4,0.38+0.19*rnd(n))
    # Built-in storage, linen, bedside lighting and a timber picture rail.
    var bx=bed+side*1.08
    s.put(bx,y+0.304,0.844-z,0.486,0.599,0.51,wood,1,3)
    s.put(bx,y+0.645,0.844-z,0.235,0.051,0.243,BRASS,2,1)
    s.put(bx,y+0.811,0.844-z,0.039,0.311,0.039,BRASS,2,1)
    s.put(bx,y+0.994,0.844-z,0.335,0.335,0.335,0xFFE2A5,7,1)
    for j in range(3):
        s.put(sx+side*0.207,y+0.696,z-2.293+Float32(j)*0.612,0.274,0.484,0.526,IVORY if j==1 else accent,8,3,0,0,side*0.233)
    for j in range(7):
        s.put(bath+Float32(j-3)*0.191,y+0.332,z-2.432,0.149,0.465,0.23,accent if j%2==0 else wood,8)
    s.put(bath,y+0.563,z-2.44,1.579,0.073,0.383,wood,1)
    s.put(bath,y+0.13,z-2.44,1.579,0.13,0.383,wood,1)
    # Low lounge table, books, woven trim and a reading lamp.
    var tx=x+side*1.025
    var tz=z-1.764
    if w>5.41:
        s.put(tx,y+0.443,tz,0.64,0.069,0.83,wood,1,3)
        s.put(tx,y+0.226,tz,0.158,0.421,0.162,INK,2,1)
        s.put(tx,y+0.488,tz,0.297,0.04,0.393,0xC4A373,8,0,0.13)
        s.put(tx,y+0.519,tz,0.255,0.03,0.362,accent,8,0,-0.15)
    for j in [-1,1]:
        s.put(x+Float32(j)*w*0.29,y+0.026,-0.48,0.025,0.009,d*0.32,IVORY,8)
        s.put(x,y+0.026,-0.48+Float32(j)*d*0.16,w*0.58,0.009,0.027,IVORY,8)
    s.put(bath,y+1.544,z-2.279,1.197,0.844,0.049,accent,14,0,0,0,0,Float32(n+25))
    s.put(x-side*(w/2-0.136),y+1.66,1.52-z,1.64,0.861,0.05,accent,14,0,PI/2,0,0,Float32(n+9))
    s.put(counter,y+1.05,1.511-z,0.166,0.143,0.166,IVORY,0,1)
    s.put(counter,y+1.14,1.76-z,0.11,0.369,0.119,FIR,2,1)
    if w>5.5:
        planter(s,x+0.63*side,y,0.45-z,0.38)
    if w>8.56:
        # Larger plans have a second berth separated by a wood screen.
        var x2=x+side*(w*0.5-1.705)
        s.solid(x2,y+0.267,-z+1.651,1.352,0.519,2.133,wood,1,3)
        s.put(x2,y+0.586,-z+1.651,1.36,0.161,2.142,IVORY,8,3)
        s.put(x2,y+0.707,-z+0.912,1.019,0.211,0.402,accent,8,2)
        for j in range(9):
            s.put(x2+Float32(j-4)*0.165,y+1.365,-z+2.88,0.068,2.73,0.101,wood,1)
        s.volume(x2,y+1.365,-z+2.88,1.457,2.73,0.11)
    if d>8.3:
        s.solid(bed,y+1.4,2.93-z,1.93,2.8,0.128,0xD0BDA0)
        var tx2=x+side*1.04
        s.put(tx2,y+0.246,0.54,0.247,0.463,0.247,wood,1,1)
        s.put(tx2,y+0.048,0.54,0.49,0.07,0.49,INK,2,1)
        s.put(tx2,y+0.495,0.54,0.857,0.081,0.857,wood,1,1)
        s.put(tx2+0.106,y+0.554,0.583,0.292,0.041,0.361,accent,8,0,0.24)
        s.put(tx2-0.173,y+0.617,0.341,0.117,0.171,0.117,IVORY,0,1)
        s.put(bed,y+1.631,3.039-z,1.348,0.841,0.063,accent,14,0,0,0,0,Float32(n+2))
    if w>4.24:
        # Dress the wall between the sleeping alcove and entry partitions.
        var r=x-side*(w*0.5-0.135)
        var f=Float32(-0.15)
        s.put(r,y+1.582,f,1.766,1.065,0.061,accent,14,0,PI/2,0,0,Float32(n+3))
        s.put(r+side*0.126,y+0.772,f,0.363,0.073,1.578,wood,1,3)
        for j in [-1,1]:
            s.put(r+side*0.126,y+0.37,f+Float32(j)*0.631,0.275,0.776,0.069,wood,1)
        if n%3:
            planter(s,r+side*0.157,y+0.807,f+0.422,0.234)
        for i in range(3):
            s.put(r+side*0.134,y+0.837+Float32(i)*0.051,f-0.309,0.235,0.049,0.338,accent if i!=1 else IVORY,8,0,0.093*Float32(i))
        s.put(r+side*0.027,y+0.083,f,0.051,0.16,1.763,wood,1)
    if w>6.6 and w<=8.56:
        var desk=x+side*1.34
        s.put(desk,y+0.751,0.782-z,1.11,0.09,0.56,wood,1,3)
        for j in [-1,1]:
            s.put(desk+Float32(j)*0.448,y+0.369,0.782-z,0.063,0.737,0.503,INK,2)
        chair(s,desk,y,1.409-z,0,accent)
    s.view(4,n,x+side*0.135,1.58+y,z-1.21,-side*0.228,-0.144,Float32(group))
    s.view(5,n,x,1.58+y,z+0.92,0,-0.08,Float32(group))

def tower(mut s:Site,z:Float32,rise:Float32,levels:Int,group:Int):
    # Enclose only the outside of the landings. The stair and gallery sides
    # stay open so the ramp and landing widths are unchanged.
    var x=Float32(-3.17)
    var back=z+3.59
    var cap=rise+1.247
    var brick=0xA06450 if group%3 else 0x975944
    s.solid(x,cap/2,back,2.735,cap,0.248,brick,17)
    s.solid(x-1.257,cap/2,back-0.86,0.218,cap,1.875,brick,17)
    s.put(x,cap+0.034,back-0.84,2.789,0.155,2.051,0xDEB58B,3)
    for i in range(10):
        s.put(x,cap+0.12+Float32(i)*0.099,back-0.84,2.697-Float32(i)*0.269,0.104,1.934,brick,17)
    for side in [-1,1]:
        var k=Float32(side)
        s.put(x+k*0.799,cap+0.59,back-0.84,2.002,0.127,2.609,0x635F59,6,0,0,0,-k*0.61)
        s.beam(x,cap+1.14,back+0.439,x+k*1.598,cap+0.04,back+0.439,0.149,IVORY)
        s.put(x+1.253*k,cap/2,back+0.124,0.23,cap,0.187,brick,17)
    for k in range(levels):
        var y=Float32(k)*STEP+1.994
        s.put(x,y,back+0.137,0.67,1.295,0.047,0x364748,2)
        for j in [-1,1]:
            s.put(x+Float32(j)*0.356,y,back+0.162,0.076,1.406,0.082,IVORY,2)
            s.put(x,y+Float32(j)*0.685,back+0.16,0.791,0.091,0.147,IVORY,2)
        s.put(x,y+0.265,back+0.172,0.682,0.049,0.07,IVORY,2)
    for i in range(6):
        s.put(x+Float32(i)*0.509-1.274,2.369,back+0.99,0.035,0.052,2.151,0x545B59,2,0,0,0.41)
    s.put(x,2.287,back+0.99,3.139,0.12,2.179,0x7D7771,6,0,0,0.41)
    for j in [-1,1]:
        s.put(x+Float32(j)*1.158,0.914,back+1.759,0.237,1.99,0.23,0x785338,1)
    s.put(x,0.398,back+1.415,2.529,0.794,0.583,brick,17)
    s.put(x,0.829,back+1.415,2.637,0.106,0.645,0xB7A18A,3)

def end_bay(mut s:Site,side:Float32,w:Float32,d:Float32,levels:Int,group:Int,col:Int):
    # Stepped cladding on the blank ends, with boxed-out upper storeys.
    var depth=Float32(0.615)+0.486*rnd(group+17)
    var width=d*0.607
    var axis=side*(w/2+depth/2-0.025)
    var face=side*(w/2+depth)
    var offset=Float32(0.346 if group%2 else -0.507)
    var h=STEP*Float32(levels-1)
    s.put(axis,STEP+h*0.5,offset,depth,h+0.134,width,col,18)
    s.put(axis,STEP-0.097,offset,depth+0.146,0.174,width+0.167,0x6A4D37,1)
    s.put(axis,STEP+h+0.164,offset,depth+0.425,0.14,width+0.65,0x514538,6,0,0,0,-side*0.109)
    for j in [-1,1]:
        var u=offset+Float32(j)*width*0.383
        s.beam(face-side*0.119,STEP-0.193,u,side*w*0.5,STEP-0.869,u,0.145,0x564336)
        s.put(face+side*0.053,STEP+h*0.5,u,0.113,h+0.124,0.056,0x634E3D,1)
    for k in range(1,levels):
        var y=Float32(k)*STEP+1.562
        for j in [-1,1]:
            var u=offset+Float32(j)*width*0.242
            s.put(face,y,u,0.084,1.567,1.533,0x465B5D,2)
            for q in [-1,1]:
                s.put(face+side*0.071,y+Float32(q)*0.754,u,0.153,0.099,1.65,IVORY,1)
                s.put(face+side*0.071,y,u+Float32(q)*0.789,0.117,1.591,0.077,IVORY,1)
            s.put(face+side*0.083,y,u,0.128,1.537,0.046,IVORY,2)
            s.put(face+side*0.083,y+0.327,u,0.128,0.043,1.591,IVORY,2)

def laundry(mut s:Site,x:Float32,w:Float32,d:Float32,index:Int):
    # The lease specifies 14 W/14 D for Phase I and 6 W/12 D for II.
    # The room split and exact facade openings are design choices.
    var phase_two=index==1 or index==2
    var washers=3 if phase_two else (6 if index==0 else 4)
    var dryers=6 if phase_two else washers
    var columns=1+(washers+dryers+1)//2
    var face=0x435D58 if phase_two else (0x2D464A if index==0 else 0x734B36)
    var z=d/2
    s.put(x,0.009,0,w,0.018,d,0x9A958B,33)
    s.solid(x-w/2,1.44,0,0.139,2.88,d,IVORY,27)
    for side in [-1,1]:
        var t=Float32(side)
        for end in [-1,1]:
            var a=Float32(end)
            if end<0 and index!=0:continue
            s.solid(x+t*(w+1.5)/4,1.435,z*a,(w-1.5)/2,2.87,0.15,0x77897F if end==1 else IVORY,30)
            s.put(x+t*0.762,1.16,z*a,0.098,2.32,0.193,OAK,1)
        if side<0 and index!=0:
            s.solid(x,1.44,-z,w,2.88,0.158,face,5)
            s.put(x,1.872,0.11-z,2.158,1.107,0.064,OAK,1)
            s.put(x,1.872,0.147-z,2.022,0.988,0.019,IVORY,14,0,0,0,0,Float32(index+3))
            continue
        s.put(x,2.568,z*t,1.57,0.617,0.162,OAK,1)
        s.put(x,2.549,(z+0.09)*t,1.387,0.349,0.026,FIR,9,6,Float32(0 if side>0 else PI),0,0,0)
        s.put(x,2.747,t*1.617,0.453,0.111,1.128,0xFFEAC9,29,3,0,0,0,0.558)
    # Keep one washer and dryer side by side at floor height. A pair
    # occupies each following column except the final odd dryer.
    for j in range(columns):
        var v=(Float32(j)-Float32(columns-1)/2)*0.898
        var u=x-w/2+0.575
        for k in range(2):
            var order=j if j<2 else 2*j-2+k
            if (j<2 and k>0) or order>=washers+dryers:continue
            var dryer=order==1 or order>=washers+1
            var y=0.556+Float32(k)*1.06
            s.solid(u,y,v,0.895,1.051,0.836,0xD1D7D4,2,3)
            s.put(u+0.455,y-0.041,v,0.603,0.081,0.603,INK,2,1,0,0,PI/2)
            s.put(u+0.506,y-0.041,v,0.48,0.034,0.48,0x4A413C if dryer else 0x507179,2,1,0,0,PI/2)
            s.put(u+0.447,y+0.364,v,0.041,0.132,0.771,face,2)
            s.put(u+0.469,y+0.362,v-0.193,0.022,0.062,0.156,0xFFAE52 if dryer else 0x7FD7DF,2)
            s.put(u+0.485,y+0.367,v,0.084,0.034,0.084,IVORY,2,1,0,0,PI/2)
            s.put(u+0.469,y+0.361,v+0.204,0.021,0.061,0.18,0xA4DACA,29)
    var bench=x+w/2-0.493
    s.solid(bench,0.455,0,0.784,0.91,4.546,face,30)
    s.put(bench,0.942,0,0.879,0.082,4.599,0xD2B58A,1,3)
    for i in range(4):
        for j in range(3):
            s.put(bench,1.031+Float32(j)*0.093,Float32(i)*0.548-1.031,0.527,0.098,0.41,0x789B96 if (j+i+index)%3 else IVORY,28,3)
    s.view(0,34+index,x,1.61,z-0.476,-0.32,-0.166,d)

def row_house(mut s:Site,group:Int,cx:Float32,cz:Float32,angle:Float32,w:Float32,d:Float32,count:Int,levels:Int,reverse:Bool=False):
    var center=turn(cx,cz,A)
    var yaw=A+angle+Float32(PI if reverse else 0)
    s.lot(center.x,center.z,w+2,d+6.94,yaw,Float32(1.18) if group==8 else -999)
    var palette:List[Int]=[0x9C6947,0x928E6E,0x747C70,0xAE8057,0x7D5340,0x66786F]
    if group in [1,2,3,4,5]:
        palette=[0x98816A,0x9A845B,0x8B8667,0x998764,0x947F55,0x798373]
    elif group>8:
        palette=[0xA36639,0x8D966F,0x828973,0x955733,0x905330,0x737F65]
    var z=d*0.5
    var rise=STEP*Float32(levels)
    # The foundation and gallery skirt meet the graded hillside on the low side.
    s.put(0,-1.741,0,w+0.123,3.107,d+0.08,0x958276,3)
    s.put(0,-1.74,z+0.913,w+0.117,3.108,1.811,0x977F67,3)
    s.view(3,group,-w*0.31,1.65,z+1.14,1.42,-0.06)
    for l in range(levels):
        var y=Float32(l)*STEP
        var bays=count//levels+Int(l<count%levels)
        # Western 40 and 50, eastern 600 and 900, one provisional
        # room in the long 100 block. Preserve the home sequence on each floor.
        var shared= -1
        if l==0:
            if group==8 and angle>1:shared=0
            if group==4:shared=1
            if group==5 and w>20:shared=2
            if group==11:shared=3
            if group==13:shared=4
        var common=Float32(0 if shared<0 else (4.68 if shared==0 else 3.98))
        var pitch=(w-common)/Float32(bays)
        s.floor_at(0,y,0,w+0.2,d+0.17,0xB0815D)
        s.floor_at(0,y,z+0.951,w+0.23,1.82,0xA9A291,3)
        s.solid(w/2,y+1.44,0,0.172,2.88,d,IVORY)
        var offset=Float32(0)
        for i in range(bays):
            if shared>=0 and i==bays//2:
                laundry(s,Float32(i)*pitch-w/2+common/2,common,d,shared)
                offset=common
            var x=(Float32(i)+0.5)*pitch-w*0.5+offset
            apartment(s,x,y,pitch,d,palette[(group+(i//2)+l//2)%6],group)
            s.put(x-pitch/2,y+1.49,z+1.757,0.118,3.02,0.118,0x626363,2)
        if l>0:
            for t in [-1,1]:
                var q=Float32(t)
                var width=w/2-4.05
                if width>0:
                    s.solid(q*(4.05+width/2),y+0.522,z+1.838,width,1.044,0.054,0x7C7970,16,6)
                    s.put(q*(4.05+width/2),y+1.071,z+1.838,width,0.075,0.083,IVORY,2)
        if l+1<levels:
            # A stepped mesh over a continuous walking ramp, with a landing at each end.
            var stair=z+2.65
            s.volume(0,y,stair,4.92,STEP,1.56,2)
            for i in range(18):
                var f=Float32(i+1)/18
                s.put(-2.46+(f-0.02778)*4.92,y+STEP*f-0.093,stair,0.279,0.186,1.55,0x948D81,2)
                s.put(-2.46+f*4.92,y+STEP*f+0.47,stair+0.74,0.032,0.98,0.032,0x76746F,2)
            s.beam(-2.46,y+1.035,stair+0.74,2.46,y+STEP+1.035,stair+0.74,0.075,IVORY,2)
            s.floor_at(-3.23,y,stair,1.57,1.63,0xA9A291,3)
            s.floor_at(3.23,y+STEP,stair,1.57,1.63,0xA9A291,3)
    if group==8:
        for i in range(38):
            var u=Float32(i)*4.09-76.44
            if angle>1 and abs(u+6.032)<1.485:continue
            planter(s,u,0,-z-0.362,0.504)
            if i%3==0:
                s.put(u,1.927,-z-0.398,1.48,3.981,0.02,IVORY,10,6,rnd(i)*6,0,0,2)
    if group in [1,4,6,11,13,14,15]:
        tower(s,z,rise,levels,group)
    if group!=8:
        end_bay(s,Float32(1 if group%2 else -1),w,d,levels,group,palette[(group+1)%6])
    # End panels, galvanized waterspouts and pier bases under each projecting gallery.
    for j in [-1,1]:
        var q=Float32(j)
        s.put(q*(w/2-0.402),rise*0.5,z+1.805,0.122,rise,0.122,0x565A5A,2,1)
        s.put(q*(w/2-0.209),0.501,z+1.693,0.55,1.002,0.566,0x886554,3)
        for i in range(levels):
            s.put(q*(w/2+0.307),Float32(i)*STEP+1.673,0,0.045,1.485,2.614,0x465B60,2)
            for t in [-1,1]:
                s.put(q*(w/2+0.337),Float32(i)*STEP+1.674,Float32(t)*1.275,0.118,1.582,0.093,IVORY,2)
                s.put(q*(w/2+0.337),Float32(i)*STEP+1.674+Float32(t)*0.74,0,0.118,0.093,2.657,IVORY,2)
            s.put(q*(w/2+0.337),Float32(i)*STEP+1.674,0,0.118,1.545,0.063,IVORY,2)
        var edgeX=Float32(j)*(w/2-0.22)
        s.put(edgeX,rise*0.5,z+1.686,0.224,rise,0.224,0x55493C,1)
        # Keep the cladding outboard of the inhabited partition and its furnishings.
        s.put(q*(w/2+0.157),rise*0.5,0,0.194,rise+0.194,d+0.254,palette[group%6],5)
    for l in range(levels):
        var y=Float32(l)*STEP
        s.put(0,y+2.811,z+1.867,w+0.317,0.172,0.171,0xEBDEC5,2)
        s.put(0,y-0.103,z+1.91,w+0.257,0.196,0.1,0xD3C8AC,2)
        for j in range(Int(w/3.2)):
            var edge=Float32(j)*3.2-w/2+0.91
            if l>0 and abs(edge)>4.22:
                s.put(edge,y+0.54,z+1.88,0.053,1.103,0.051,IVORY,2)
    for i in range(1,Int(w/5)):
        var u=Float32(i)*5-w*0.5
        planter(s,u,0,z+1.43,0.424)
    # The long wing has one shallow roof plane per side, broken by transverse
    # expansion joints. The strip of glazing below the caps lights the arcade.
    if group==8:
        s.put(0,rise-0.053,0,w+0.313,0.178,d+0.372,0xDBCDB6)
        s.put(0,rise+0.311,0.421,w+0.87,0.186,d+3.232,0x876C55,6,0,0,0.079)
        s.put(0,rise-0.096,z+2.011,w+0.87,0.184,0.126,0xB49F82,2)
        for i in range(45):
            var rib=Float32(i-22)*3.615
            s.put(rib,rise+0.419,0.421,0.052,0.055,d+3.064,0x645248,2,0,0,0.079)
        for i in range(3):
            var seam=Float32(i)*36-30.29
            s.put(seam,rise+0.527,0.421,0.469,0.224,d+3.224,0x4B4944,6,0,0,0.079)
        return
    # Three-storey chevron blocks have lower ridges than the eastern lofts.
    if group==6 or group==7:
        var span=w/4
        for i in range(4):
            var q=(Float32(i)-1.5)*span
            var step=Float32(i%2)*0.272
            s.put(q,rise+0.099+step,0,span+0.173,0.667,d+0.44,0x8D7460,5)
            s.put(q,rise+0.389+step,0.435,span+0.476,0.197,d+3.877,0x856C52,6,0,0,0.058)
            s.put(q,rise+step,z+2.311,span+0.496,0.178,0.16,0xC5B695,2)
            s.put(q+span*0.295,rise+0.687+step,-1.926,0.683,0.701,0.662,0x636461,2)
            s.put(q+span*0.295,rise+1.069+step,-1.926,0.841,0.083,0.811,0x404B4B,2)
        return
    # Shallow stepped shed roofs, fascia and a brick ventilation stack.
    s.put(0,rise-0.102,0,w+0.25,0.24,d+0.5,0xD7CAB7)
    var awnings=max(1,Int(w/12))
    for i in range(awnings):
        var aw=w/Float32(awnings)
        var off=(Float32(i)+0.5)*aw-w*0.5
        s.put(off,rise-0.184,z+1.429,aw+0.08,0.155,3.266,0x4D5551,6,0,0,0.114)
        s.put(off,rise-0.1,z+2.97,aw+0.08,0.104,0.108,IVORY,2)
        if i%2==0:
            s.put(off,rise+0.409,-0.5,aw*0.82,1.264,d+1.58,palette[(i+group)%6],5)
            s.put(off,rise+1.423,-0.64,aw*0.924,0.255,d+2.38,0x665847,6,0,0,-0.123)
    s.put(0,rise+0.65,0.84,w+1.16,0.235,d+3.2,0x4A4A45,6,0,0,0.106)
    s.put(0,rise+0.495,0,w,1.09,d,0x785442,5,0,0,0.089)
    # Glazed upper strip in the architects' oblique views, with metal dividers.
    if group in [1,4,5,11,13,14,15]:
        var span=w*0.676
        var top=rise+1.366
        s.put(0,top,z+0.509,span,0.914,0.185,0x3C5059,2,0,0,0.109)
        for k in [-1,1]:
            s.put(0,top+Float32(k)*0.48,z+0.523,span+0.12,0.105,0.362,0x626863,2)
        var panes=max(2,Int(span/1.524))
        for j in range(panes+1):
            s.put(span*(Float32(j)/Float32(panes)-0.5),top,z+0.639,0.052,0.924,0.075,0x989B94,2,0,0,0.109)
    s.put(w*0.31,rise*0.5+0.92,-z-0.285,1.6,rise+1.83,0.67,0x915747,3)
    s.put(w*0.31,rise+1.89,-z-0.285,1.76,0.16,0.86,INK,2)

def homes(mut s:Site):
    # Building IDs are design indices, never resident addresses.
    row_house(s,1,82.936,-6.089,1.237,19.041,7.975,8,3)
    row_house(s,2,91.894,-14.872,-0.29,9.239,8.656,4,2)
    row_house(s,3,108.052,-17.963,0.007,13.369,8.637,4,2)
    row_house(s,4,125.825,-18.099,0.021,14.426,8.451,6,3)
    row_house(s,5,139.595,-9.263,-1.554,26.918,8.091,12,3)
    row_house(s,5,126.486,6.242,0.008,15.572,7.46,7,3)
    row_house(s,6,164.62,-4.239,-0.722,30.12,10.107,12,3)
    row_house(s,6,192.369,-8.617,0.783,29.198,9.803,12,3)
    row_house(s,7,217.53,-6.744,-0.753,23.192,9.866,10,3)
    row_house(s,7,243.999,-8.0,0.749,28.975,9.556,12,3)
    row_house(s,8,172.72,37.71,3.141593,161.50,7.10,26,2)
    row_house(s,8,172.72,47.08,0.0,161.50,7.10,25,2)
    row_house(s,9,274.44,-8.546,-0.74,18.32,8.766,7,3)
    row_house(s,10,282.643,8.26,-0.943,10.809,7.6,4,2)
    row_house(s,11,313.555,2.362,0.207,37.496,10.181,15,3)
    row_house(s,12,269.699,42.07,3.868,13.858,7.46,4,3)
    row_house(s,13,288.699,48.759,3.119,17.82,8.573,7,3)
    row_house(s,14,309.449,49.452,3.2,17.926,9.154,7,3)
    row_house(s,15,333.565,45.131,2.76,19.144,8.335,7,3)
    row_house(s,16,330.172,23.701,-0.739,18.045,8.374,7,3)
    # Naturally lit winter garden between the two long residential wings.
    var base=turn(172.72,42.395,A)
    s.origin=Vec3(base.x,1.32,base.z)
    s.rot=A
    s.floor_at(0,0,0,161.5,2.26,0xC9AB80,1)
    for i in range(39):
        var x=Float32(i-19)*4.175
        s.put(x,6.31,0,0.115,0.23,2.294,INK,2)
        s.put(x,6.52,0,4.171,2.295,0.014,IVORY,4,6,0,PI/2)
        s.put(x,5.973,0,0.113,0.394,0.113,0xFFE4B0,7,1)
    for i in [-1,1]:
        s.view(8,1 if i<0 else 2,Float32(i)*78.6,1.6,0,-Float32(i)*PI/2,-0.03)

    # The projecting entry canopies follow the western end of the long footprint.
    for i in range(3):
        var x=Float32(-75.3 if i==0 else -55.19)
        var w=Float32(10.62 if i==0 else 6.923)
        var d=Float32(4.51 if i==0 else 4.977)
        var sign=Float32(1 if i==2 else -1)
        if i==2:d=9.93
        var z=sign*(10.12+d*0.5)
        s.floor_at(x,0,z,w,d,0xB59773)
        s.put(x,3.027,z,w+0.42,0.226,d+0.19,0x524A41,6)
        for t in [-1,1]:
            var u=x+Float32(t)*(w/2-0.193)
            s.put(u,1.516,z+sign*(d/2-0.193),0.202,3.041,0.201,OAK,1)
            s.put(u,0.493,z+sign*(d/2-0.193),0.436,0.991,0.436,0x8B6D5A,3)
        pendant(s,x,2.89,z)
        s.put(x,0.469,z,w*0.384,0.19,0.57,OAK,1,3)
        for t in [-1,1]:
            s.put(x+Float32(t)*w*0.163,0.212,z,0.086,0.427,0.527,INK,2)

    court_arrival(s)

def hood(mut s:Site,x:Float32,z:Float32,w:Float32,a:Float32):
    var p=turn(x,z,A)
    s.origin=Vec3(p.x,s.height(p.x,p.z),p.z)
    s.rot=A+a
    var bays=max(1,Int(w/2.82))
    var pitch=w/Float32(bays)
    s.put(0,2.836,0,w+0.18,0.129,5.325,0xD9DAD1,6,0,0,0.056)
    for t in [-1,1]:
        var side=Float32(t)
        s.put(0,2.827-side*0.147,side*2.635,w+0.28,0.219,0.114,0xCACCC3,2)
    for j in range(bays+1):
        var u=Float32(j)*pitch-w*0.5
        var q=s.pos(u,0,0)
        var h=s.height(q.x,q.z)-s.origin.y
        s.put(u,2.75,0,0.079,0.142,5.292,0x757E78,2,0,0,0.056)
        for t in [-1,1]:
            var v=Float32(t)*1.953
            s.put(u,1.301+h*0.5,v,0.102,3.16-h,0.103,0x66706D,2)
            s.put(u,h+0.112,v,0.314,0.468,0.33,0xAA9983,3,3)
            s.beam(u,2.088,v,u,2.674,v*0.584,0.073,0x576467,2)
        if j==bays or j%3==1:continue
        var c=Float32(1 if j%2 else -1)
        var col=0x797F81 if j%2 else 0x53594D
        u+=0.5*pitch
        s.solid(u,h+0.611,0,1.873,0.774,4.361,col,2,3)
        s.put(u,h+1.176,c*0.179,1.644,0.655,2.756,0x32434A,2,3)
        s.put(u,h+1.501,c*0.179,1.693,0.124,2.653,col,2,3)
        for k in [-1,1]:
            for t in [-1,1]:
                var v=Float32(t)
                var wx=u+v*0.914
                s.put(wx,h+0.326,Float32(k)*1.436,0.64,0.197,0.64,INK,2,1,0,0,PI/2)
                s.put(wx+v*0.105,h+0.326,Float32(k)*1.436,0.389,0.037,0.389,0xA2A39D,2,1,0,0,PI/2)
                s.put(u+v*0.624,h+0.732,Float32(k)*2.17,0.482,0.144,0.068,IVORY if k==1 else 0x9F3023,2,3)

def court_arrival(mut s:Site):
    # Broken white shelter roof tracing the perimeter of the eastern loop.
    hood(s,300.9,-15.54,22.3,-0.013)
    hood(s,320.34,-13.38,17.55,0.232)
    hood(s,335.685,-8.69,14.684,0.392)
    hood(s,344.87,-1.27,10.12,0.974)
    hood(s,352.06,14.31,10.83,1.379)
    hood(s,351.71,24.493,9.46,1.899)
    s.rot=A
    s.origin=Vec3()
    var p=turn(336.763,0.912,A)
    s.view(0,24,336.763,s.height(p.x,p.z)+1.65,0.912,-1.132,-0.036)
    s.view(0,25,200,156,190,0,-0.75)
    # Public-side viewpoints between galleries, with no cuts through the tree belt.
    var q=turn(189,16.61,A)
    s.view(0,23,189,s.height(q.x,q.z)+1.66,16.61,-0.04,0.123)
    q=turn(291.6,19.88,A)
    s.view(0,27,291.6,s.height(q.x,q.z)+1.66,19.88,0.774,0.164)
    q=turn(96.4,-5.15,A)
    s.view(0,28,96.4,s.height(q.x,q.z)+1.66,-5.15,0.94,0.145)
    for i in range(4):
        var x=Float32(97.76 if i<2 else 112.263)+Float32(i%2)*1.247
        var z=Float32(-8.776 if i<2 else 1.351)
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        s.put(x,y+2.764,z,3.844,5.978,0.02,IVORY,10,6,Float32(i),0,0,0)
        for j in range(15):
            var a=Float32(j)*2.4
            var px=x+sin(a)*0.993;var pz=z+cos(a)*1.197
            var u=turn(px,pz,A)
            s.put(px,s.height(u.x,u.z)+0.352,pz,0.949,0.927,0.02,IVORY,10,6,a,0,0,Float32(j%3+3))
    for i in range(17):
        var x=173.68+Float32(i)*0.54
        var z=11.61-1.8*sin(Float32(i)*0.288)
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        var r=0.591+0.41*rnd(i+93)
        s.put(x,y+0.147,z,r,r*0.751,r*0.872,0xB7977B,3,2,Float32(i),0.18,-0.26)
        s.put(x,y+0.413,z-0.513,1.114,1.07,0.019,IVORY,10,6,Float32(i),0,0,Float32(i%3+3))
    for i in range(13):
        var f=Float32(i)
        var x=65.546+f*0.514
        var z= -13.229+f*0.992
        var b=turn(x,z,A)
        var size=0.572+0.562*rnd(8+i)
        s.put(x,s.height(b.x,b.z)+0.115,z,size,size*0.681,size*1.129,0xAC9079,3,3,f,0.18,0.1)
    for k in range(4):
        var x=71.67+Float32(k)*0.908
        var z=Float32(5.115)
        var point=turn(x,z,A)
        var y=s.height(point.x,point.z)
        for v in [-1,1]:
            s.put(x,y+0.343,z+Float32(v)*0.294,0.045,0.734,0.046,0x606B69,2,1)
        s.put(x,y+0.715,z,0.051,0.057,0.632,0x606B69,2)
    s.rot=0
