"""Garden, pavement and market details shared by the two Aspen streets.

All dimensions are in metres. Window pivots use the shop's local frame, with
positive z towards the street. Pool and walk details use the site coordinates.
"""
from std.math import cos, sin
from flint.core.math import Vec3
from fountain_recipe import stone_tints, stone_depths, stone_finishes, HEAD, SILL
from kit import Set, CHAR, INK, LINEN, SNOW, OAK, TRIM, EBONY, PI, BRONZE, rnd
from interior import warm
from alpine import valley


def shade_tree_bed(mut s:Set,x:Float32,y:Float32,z:Float32,span:Float32,k:Int):
    # Group stems in drifts instead of filling a rectangular planter uniformly.
    # Pairs of bent leaves spring from one crown, with small highlights of bloom.
    var palette:List[Int]=[0xC888AB,0xF6ECBE,0xA75585,0xEE9247,0xE8DCD5]
    for j in range(11):
        var q=k*113+j*31
        var u=x+(Float32(j)/10-0.5)*span
        var v=z+0.127*sin(u*12.202)+0.058*rnd(q+3)
        var length=0.219+0.31*rnd(q+5)
        for m in range(5):
            var theta=Float32(m)*2.4+u*6.72
            var reach=0.576+0.51*rnd(q+m)
            var h=length*reach
            var blade=0x80A344 if m==2 else 0x44634B if m==1 else 0x597D33
            s.put(u+0.095*sin(theta),y+0.312*h,v+0.095*cos(theta),0.254+h*0.402,h*1.18,h*0.706,blade,30,16,theta,0.374+0.119*Float32(m),0.191,0.541)
        if j%2==0:
            var stem=Vec3(u,y+length*0.954,v+0.099)
            s.rod(Vec3(u,y,v),stem,0.008,0x506739,33)
            for m in range(3):
                var theta=Float32(m)*2.092
                s.put(u+0.043*sin(theta),stem.y+0.042*rnd(q+m),stem.z+0.041*cos(theta),0.111,0.1,0.124,palette[(j//4+k)%5],33,27,theta,0.731)


def promenade_guard(mut s:Set,x:Float32,z:Float32,w:Float32):
    # Light iron enclosure at the pool's far coping. Overall height 1.06 m.
    for j in range(2):
        var y=0.416+0.605*Float32(j)
        s.put(x,y,z,w,0.047,0.051,0x393B3A,2,1)
    s.put(x,1.064,z,w+0.058,0.048,0.073,0x735946,1,1)
    s.put(x,1.103,z,w+0.058,0.038,0.082,SNOW,11,7)
    var count=Int(w/0.145)
    for j in range(count+1):
        var u=x+w*(Float32(j)/Float32(count)-0.5)
        if j%10==0 or j==count:
            s.put(u,0.714,z,0.048,0.752,0.054,0x353432,2)
            s.put(u,0.354,z,0.116,0.048,0.128,0x534D43,2,1)
        else:
            s.put(u,0.72,z,0.017,0.581,0.022,0x444642,2)
    s.block(x,z,w,0.084)


def chaise(mut s:Set,u:Float32,i:Int):
    # Contoured aluminium frames on individual feet, with rolled linen towels.
    var z=Float32(9.033)
    var pitch=0.759+0.126*sin(Float32(i)*2.961)
    var textile=0xE7DDCB if i%3 else 0xD6CFBF
    s.block(u,z,0.743,1.942)
    for k in [-1,1]:
        var a=u+Float32(k)*0.347
        s.put(a,0.336,z,0.042,0.064,1.954,0x543E33,2,1)
        for n in [-1,1]:
            var v=z+Float32(n)*0.737
            s.rod(Vec3(a,0.004,v+0.053*Float32(n)),Vec3(a,0.333,v),0.043,CHAR)
            s.put(a,0.023,v+0.053*Float32(n),0.061,0.045,0.059,INK,2,2)
        s.rod(Vec3(a,0.346,z+0.321),Vec3(a,0.352+sin(pitch)*0.977,z+0.321+cos(pitch)*0.977),0.044,0x4A3829)
        s.rod(Vec3(a,0.338,z+0.913),Vec3(a,0.345+sin(pitch)*0.52,z+0.326+cos(pitch)*0.52),0.031,CHAR)
        s.put(a,0.337,z+0.319,0.079,0.039,0.079,BRONZE,2,2,0,0,PI/2)
    for j in range(7):
        s.put(u,0.343,z-0.921+0.211*Float32(j),0.694,0.031,0.107,0x85573A,1,1)
    s.put(u,0.431,z-0.318,0.69,0.119,1.366,textile,35,7)
    s.put(u,0.414+sin(pitch)*0.486,z+0.248+cos(pitch)*0.486,0.692,0.126,0.975,textile,35,7,0,-pitch)
    for j in range(3):
        var d=0.312+Float32(j)*0.227
        s.put(u,0.469+sin(pitch)*d,z+0.194+cos(pitch)*d,0.651,0.009,0.022,0xB5A999,5,1,0,-pitch)
    if i==1 or i==5:
        s.put(u,0.515,z-0.447,0.515,0.078,0.486,0x538689,22,7,0.029)
        s.put(u,0.568,z-0.506,0.502,0.042,0.315,LINEN,35,7,0.029)
    else:
        var v=z-0.748+rnd(49+i)*0.192
        s.put(u,0.574,v,0.17,0.527,0.182,0xEFEAE2,35,2,0,0,PI/2)
        for side in [-1,1]:
            var a=Float32(side)
            s.put(u+a*0.213,0.574,v,0.173,0.018,0.184,0x948D7B,5,2,0,0,PI/2)
            s.put(u+a*0.265,0.574,v,0.121,0.005,0.133,0xB6AFA0,5,6,0,0,PI/2)
            s.put(u+a*0.267,0.574,v,0.058,0.006,0.064,0xB6AFA0,5,6,0,0,PI/2)
    if i%2==0:
        var x=u+0.637
        s.solid(x,0.223,z-0.273,0.349,0.442,0.349,0x71604D,1,5)
        s.put(x,0.448,z-0.273,0.478,0.039,0.478,0xB49872,28,2)
        s.put(x,0.476,z-0.253,0.223,0.017,0.266,0x395B59 if i==2 else 0x996949,1,1,0.23)
        s.put(x,0.49,z-0.253,0.219,0.014,0.262,LINEN,5,1,0.23)
        s.put(x,0.498,z-0.253,0.223,0.006,0.266,0x98462C if i==2 else 0x626F76,1,1,0.23)


def cafe_set(mut s:Set,x:Float32,z:Float32,i:Int):
    # Powder-coated patio chairs strung over fine tubular frames.
    s.put(x,0.025,z,0.474,0.05,0.474,CHAR,2,2)
    s.put(x,0.539,z,0.102,0.19,0.102,BRONZE,2,2)
    s.put(x,1.937,z,0.102,0.263,0.102,BRONZE,2,2)
    for j in range(8):
        var a=Float32(j)*PI/4
        s.rod(Vec3(x,1.984,z),Vec3(x+sin(a)*0.652,2.411,z+cos(a)*0.652),0.021,0x835533,1)
    for j in [-1,1]:
        var a=Float32(j)
        var u=x+a*0.857
        s.block(u,z,0.576,0.561)
        s.put(u,0.423,z,0.524,0.09,0.516,0xAA9579,5,7)
        s.put(u+a*0.276,0.727,z,0.041,0.523,0.497,0xB7A489,5,1,0,0,-a*0.146)
        for k in [-1,1]:
            var v=z+Float32(k)*0.253
            s.rod(Vec3(u-a*0.232,0,v),Vec3(u-a*0.191,0.625,v),0.031,CHAR)
            s.rod(Vec3(u+a*0.169,0,v),Vec3(u+a*0.316,1.025,v),0.034,CHAR)
            s.put(u+a*0.068,0.631,v,0.517,0.043,0.048,0x68462C,1,1)
            s.put(u,0.39,v,0.543,0.038,0.04,CHAR,2)
        s.put(u+a*0.311,1.013,z,0.042,0.044,0.549,CHAR,2,1)
        s.put(u+a*0.261,0.625,z,0.042,0.031,0.55,CHAR,2)
        var tx=x+a*0.283
        var tz=z+a*0.053
        s.put(tx,0.525,tz,0.165,0.023,0.165,LINEN,40,2)
        s.put(tx,0.582,tz,0.109,0.105,0.109,0xDECCC1,40,5)
        s.put(tx,0.637,tz,0.092,0.005,0.092,0x513427,0,2)
        s.put(tx,0.583,tz+0.054,0.074,0.017,0.079,LINEN,40,12,0,0,PI/2)
    s.put(x+0.037,0.607,z-0.218,0.12,0.207,0.12,0xCD9D69 if i%2 else 0x678688,40,20)
    for j in range(5):
        var t=Float32(j)*2.396
        var end=Vec3(x+0.039+0.061*cos(t),0.829+0.094*rnd(i*13+j),z-0.218+0.067*sin(t))
        s.rod(Vec3(x+0.037,0.671,z-0.218),end,0.006,0x446444,33)
        s.put(end.x,end.y,end.z,0.102,0.094,0.102,0xC65445 if j%3 else 0xFAD8C4,33,27,t,0.473)


def ring_buoy(mut s:Set,x:Float32,z:Float32):
    s.put(x,1.109,z+0.122,0.089,2.219,0.085,CHAR,2,1)
    s.put(x,1.53,z+0.051,0.502,0.091,0.083,CHAR,2,1)
    s.put(x,1.53,z,0.752,0.802,0.033,0x70533F,19,1)
    s.put(x,1.52,z-0.084,0.651,0.135,0.651,0xF7EAD3,35,12,0,PI/2)
    for j in range(4):
        var a=PI/4+PI/2*Float32(j)
        s.put(x+0.278*cos(a),1.52+0.278*sin(a),z-0.087,0.118,0.104,0.124,0xBD4B2D,5,7,0,0,a)
    s.put(x,1.965,z+0.034,0.741,0.043,0.086,0xC0B095,2,1)


def stone_fall(mut s:Set,x:Float32,z:Float32,w:Float32):
    # Irregular coursed quartzite relief around the central waterfall opening.
    var colors=stone_tints()
    var heights=stone_depths()
    var finish=stone_finishes()
    for row in range(11):
        var y0=Float32(row)*1.696/11
        var y1=Float32(row+1)*1.696/11
        # Split a course exactly at the reconstructed lintel and sill.
        for band in range(3):
            var low=max(y0,Float32(0) if band==0 else SILL if band==1 else HEAD)
            var high=min(y1,SILL if band==0 else HEAD if band==1 else Float32(1.696))
            if high-low<0.007:
                continue
            var y=(low+high)/2
            var start=z-w/2
            var j=0
            while start<z+w/2-0.009:
                var span=min(0.294+0.345*rnd(row*29+j*7+31),z+w/2-start)
                var a=start
                var b=start+span
                if band==1:
                    if a<z:
                        b=min(b,z-2.7025)
                    else:
                        a=max(a,z+2.7025)
                if b-a>0.009:
                    var v=(a+b)/2
                    var col=min(11,max(0,Int((0.5-(v-z)/5.405)*12)))
                    var r=min(7,max(0,Int((1.696-y)*8/1.36)))
                    var idx=r*12+col
                    s.put(x+0.022+heights[idx]+0.009*rnd(53*row+j),y,v,0.065,high-low-0.004,b-a-0.005,colors[idx],3,1,0,0,0,-finish[idx])
                start+=span
                j+=1
    for j in range(7):
        var t=Float32(j)
        s.put(x-0.431,1.784,z+(t-3)*w/7,0.957,0.044,w/7-0.011,0xAF9C77,28,1)
    for k in range(13):
        var v=z+(Float32(k)-6)*(w-1.232)/13+0.217*sin(Float32(k)*2.931)
        var length=0.062+0.247*rnd(k+43)
        s.put(x+0.05,1.817-length*0.16,v,0.333,length*1.751,0.426,0x5A7046,30,16,PI/2,0.499,0.16,0.716)
        for j in range(3):
            var a=Float32(j+k)*2.4
            var size=0.08+0.087*rnd(k*17+j)
            s.put(x+0.043+0.068*cos(a),1.886+0.096*sin(a),v+0.086*sin(a),size,size*0.78,size,0xBA4C85 if k%3 else 0xF4E4A9,33,27,a,0.428)


def bay_window(mut s:Set,x:Float32,y:Float32,w:Float32,trim:Int,seed:Int):
    # Projected box bay. Metal cap, enclosed cheeks, sill and hat brackets.
    s.put(x,y,0.188,w+0.169,1.936,0.368,trim,1)
    s.put(x,y,0.378,w,1.802,0.031,0xFACD93 if seed%3 else 0x968871,16)
    for k in [-1,1]:
        var a=Float32(k)
        s.put(x+a*(w/2+0.026),y,0.339,0.078,1.919,0.181,0xC8B080,1)
        s.put(x+a*w*0.315,y-1.136,0.241,0.087,0.364,0.339,trim,1,0,0,0.662)
    s.put(x,y-0.972,0.293,w+0.286,0.127,0.542,0xD0B890,3)
    s.put(x,y+1.015,0.219,w+0.36,0.126,0.67,CHAR,2,0,0,0.262)
    s.put(x,y+1.102,0.219,w+0.39,0.079,0.701,SNOW,11,0,0,0.262)
    s.put(x,y,0.405,0.037,1.826,0.052,trim,1)


def iron_balcony(mut s:Set,x:Float32,y:Float32,w:Float32,seed:Int):
    # A narrow Juliet balcony and a trough of seasonal herbs.
    s.put(x,y-0.926,0.429,w+0.159,0.11,0.874,0x594639,1)
    s.put(x,y-0.873,0.842,w+0.164,0.115,0.048,0x242525,2)
    s.put(x,y-0.026,0.841,w+0.178,0.064,0.076,0x32302B,2)
    for side in [-1,1]:
        var u=x+Float32(side)*(w/2+0.045)
        s.put(u,y-0.026,0.469,0.06,0.067,0.791,CHAR,2)
        s.rod(Vec3(u,y-1.401,0.102),Vec3(u,y-0.95,0.796),0.049,CHAR)
    for j in range(10):
        var u=x+(Float32(j)/9-0.5)*(w+0.116)
        s.put(u,y-0.447,0.842,0.024,0.83,0.025,CHAR,2)
    if seed%3!=1:
        s.put(x,y-0.348,0.941,w*0.856,0.218,0.26,0x66513D,1)
        s.put(x,y-0.218,0.941,w*0.869,0.111,0.273,SNOW,11,7)
        for j in range(6):
            var u=x+(Float32(j)/5-0.5)*(w*0.771)
            var theta=Float32(j+seed)*2.4
            s.put(u,y-0.179,1.06,0.436,0.421,0.314,0x627637,30,16,theta,0.56,0.168,0.692)
            s.put(u,y-0.083+0.085*sin(theta),1.018,0.256,0.137,0.218,0xBD3D4D if seed%2 else 0xF8D99D,33,11,theta)


def merchandise(mut s:Set,x:Float32,y:Float32,z:Float32,k:Int,style:Int):
    # Real under-glass foreground merchandise, aligned with the rear display.
    var timber=0x68472E
    var brass=0xB78145
    if style==0:
        # Bakery. Domed pastry stand, contrasting rolls and baguettes.
        s.put(x,y+0.128,z,0.114,0.254,0.119,brass,2,5)
        s.put(x,y+0.262,z,0.379,0.028,0.379,LINEN,40,2)
        for i in range(5):
            var a=Float32(i)*1.257
            s.put(x+0.098*sin(a),y+0.331,z+0.098*cos(a),0.102,0.108,0.128,0xD39553 if i%2 else 0xAD672B,5,11,a)
        s.put(x,y+0.299,z,0.391,0.337,0.391,0xDBC89C,27,3)
        s.put(x,y+0.481,z,0.044,0.055,0.044,BRONZE,2,3)
        for j in range(3):
            s.put(x+0.354,y+0.073+Float32(j)*0.103,z,0.251,0.101,0.187,0xCA8438,5,7,0.18)
    elif style==1:
        var colours:List[Int]=[0xA9472B,0x795134,0x306F81,0xBD662C,0xAF3622,0xA8895B]
        for j in range(3):
            var length=1.294+0.275*rnd(k*19+j)
            var u=x-0.236+Float32(j)*0.193
            s.put(u,y+length/2,z,0.141,length,0.041,colours[(k+j)%6],1,1,0,0,0.092)
            s.put(u-0.048,y+length-0.1,z+0.024,0.132,0.203,0.049,colours[(k+j)%6],1,7,0,0,0.091)
            s.put(u,y+0.617,z+0.041,0.085,0.274,0.08,CHAR,2,1)
            s.put(u-0.031,y+0.925,z+0.026,0.142,0.065,0.018,LINEN,1,1,0,0,0.09)
    elif style==2:
        # Leather satchel with gold clasp and stirrup handles.
        s.put(x,y+0.14,z,0.479,0.285,0.208,0x945235,5,7)
        s.put(x,y+0.206,z+0.111,0.471,0.134,0.035,0xA46643,5,7)
        s.put(x,y+0.144,z+0.134,0.068,0.053,0.018,brass,2,1)
        for side in [-1,1]:
            s.put(x,y+0.271,z+Float32(side)*0.073,0.219,0.029,0.235,timber,1,12,0,PI/2)
            s.put(x+Float32(side)*0.191,y+0.141,z+0.113,0.026,0.272,0.028,timber,5)
    elif style==3:
        s.put(x,y+0.161,z,0.232,0.312,0.232,0xE6CCAA,40,20)
        for j in range(7):
            var a=Float32(k+j)*2.396
            var p=Vec3(x+0.124*sin(a),y+0.547+0.21*rnd(j+k*13),z+0.144*cos(a))
            s.rod(Vec3(x,y+0.259,z),p,0.008,0x456039,1)
            s.put(p.x,p.y,p.z,0.189,0.167,0.176,0xAC5791 if j%3 else 0xF3D7A5,43,27,a,0.666)
    elif style==4:
        for j in range(5):
            var a=Float32(j)
            var angle=sin(a*2.114)*0.193
            s.put(x,y+0.043+a*0.08,z,0.411,0.078,0.293,0x8F4436 if j%2 else 0x395450,5,1,angle)
            s.put(x,y+0.043+a*0.08,z+0.009,0.391,0.057,0.301,LINEN,1,1,angle)
        s.put(x+0.389,y+0.272,z,0.216,0.533,0.216,0x6D7764,40,20)
    else:
        # Table candles and dark glass on a bronze tray.
        s.put(x,y+0.022,z,0.481,0.04,0.386,brass,2,2)
        for i in [-1,1]:
            var u=x+Float32(i)*0.104
            var h=0.177+0.134*rnd(k*13+i)
            s.put(u,y+0.04+h/2,z,0.125,h,0.125,0xE1C492,35,2)
            s.put(u,y+0.067+h,z,0.036,0.072,0.034,0xFFBE63,4,11)
            s.put(u,y+0.189,z,0.178,0.309,0.178,0xDFC899,27,2)


def retail_case(mut s:Set,style:Int,trim:Int,i:Int):
    # Four deep glazed bays with a recessed shop door on their centreline.
    var depth=0.512+0.083*Float32(i%3)
    for side in [-1,1]:
        var a=Float32(side)
        var center=2.062*a
        s.put(center,0.223,depth*0.48,2.745,0.447,depth,trim,19)
        s.put(center,0.461,depth*0.56,2.803,0.049,depth,0xB9A085,28,1)
        s.put(center,2.682,depth*0.49,2.831,0.264,depth,trim,1)
        s.put(center,2.571,depth*0.609,2.74,0.021,0.031,0xFFCE88,4)
        s.put(center,1.526,depth,2.714,2.079,0.009,0xB4D7DF,27)
        s.put(center,2.239,depth+0.011,2.71,0.052,0.058,trim,2)
        for n in range(3):
            var u=a*(0.699+Float32(n)*1.366)
            s.put(u,1.517,depth,0.053,2.164,0.063,trim,2)
            if n!=1:
                s.put(u,1.498,depth*0.53,0.056,2.101,depth*0.94,trim,1)
        # Bench-height plinths deliberately stay below the back display's focal point.
        var u=a*(1.357+1.376*Float32((i+side+2)//2%2))
        var h=0.123+rnd(i*87+side)*0.301
        s.put(u,0.481+h/2,depth*0.545,1.027,h,0.387,0x644736 if i%2 else 0xB39670,19,1)
        s.put(u,0.487+h,depth*0.545,1.068,0.037,0.423,0xD1B081,28,1)
        if side<0 and (style==2 or style==4):
            # A freestanding ceramic vessel with a single fan of foliage.
            s.put(u,0.742+h,depth*0.537,0.282,0.465,0.282,0xC28C59 if i%2 else 0x68948C,40,20)
            for j in range(5):
                var turn=Float32(j)*2.391
                s.put(u+0.109*sin(turn),1.061+h,depth*0.531+0.039*cos(turn),0.148,0.27+rnd(i+j)*0.257,0.213,0x748543,26,26,turn,0.393,0.249)
        else:
            merchandise(s,u,0.507+h,depth*0.561,i+side+2,style)
        if i%3==0 or i%3==2:
            var v=1.358*a
            s.put(v,2.345,depth*0.63,0.011,0.459,0.011,CHAR,2)
            s.put(v,2.116,depth*0.63,0.296,0.168,0.296,BRONZE,2,5)
            s.put(v,2.032,depth*0.63,0.16,0.048,0.16,0xFFD397,4,11)
    # Two shafts on black cast door escutcheons and a brass threshold.
    s.put(-0.518,1.109,0.261,0.123,0.698,0.053,trim,2,1)
    s.put(-0.518,1.11,0.315,0.049,0.637,0.071,BRONZE,2,1)
    s.put(0,0.468,0.331,1.331,0.029,0.413,BRONZE,2,1)
    warm(s,0,2.264,0.918,2.129)
    s.put(0,2.438,0.327,1.527,0.284,0.217,0x282623,1,1)
    s.put(0,2.598,0.339,1.563,0.027,0.234,BRONZE,2)
    s.put(0,2.286,0.339,1.563,0.022,0.23,BRONZE,2)
    s.sign(0,2.441,0.446,1.42,0.207,518+style)


def upper_eaves(mut s:Set,w:Float32,h:Float32,trim:Int,i:Int):
    # Staggered parapet silhouettes, pilasters and a dark gutter profile.
    if i%4==0 or i%4==3:
        s.put(0,h+0.069,0.277,w*0.536,0.529,0.291,trim,1)
        s.put(0,h+0.271,0.293,w*0.398,0.326,0.263,trim,1)
        s.put(0,h+0.444,0.314,w*0.417,0.084,0.331,0xA2987C,28)
        s.put(0,h+0.51,0.314,w*0.419,0.073,0.337,SNOW,11)
    for side in [-1,1]:
        var a=Float32(side)
        var u=a*(w/2-0.172)
        s.put(u,h/2+1.591,0.038,0.313,h-3.182,0.25,trim,1)
        s.put(u,h-0.413,0.098,0.411,0.274,0.356,0x927D63,3)
        s.put(u,3.396,0.141,0.406,0.276,0.411,0xA58F71,3)
        if side==1:
            s.put(u,h/2-0.077,0.273,0.107,h-0.719,0.116,0x5F5344,2,10)
            s.put(u,1.665,0.458,0.11,2.74,0.109,0x5F5344,2,10)
            s.rod(Vec3(u,3.016,0.458),Vec3(u,3.398,0.273),0.111,0x5F5344)
            for j in range(3):
                s.put(u,0.377+Float32(j)*1.24,0.458,0.141,0.052,0.142,BRONZE,2,10)


def garden_shop(mut s:Set,w:Float32,d:Float32,k:Int):
    # A glazed back wall through to the actual shop interior. Alternate solid
    # shelving and glass in each third of the grid. No texture stands in for
    # the rooms viewed through these panes.
    var pitch=w/5
    s.block(0,-d,w,0.17)
    s.put(0,0.23,-d,w,0.46,0.171,0x705442,19)
    s.put(0,2.827,-d,w,0.43,0.189,0x644832,19)
    s.put(0,0.458,-d-0.034,w,0.066,0.346,0x8C745D,28,1)
    s.put(0,2.541,-d,w,0.119,0.174,0x47382F,2)
    var dye=0xCEA876 if k%3 else 0xD2BA95
    for j in range(5):
        var u=Float32(j-2)*pitch
        var glazed=(j%2==1 or j==2 and k%3!=0)
        if glazed:
            s.put(u,1.49,-d,pitch-0.051,2.039,0.022,0xDBE8EA,27)
            s.put(u,1.49,-d,0.055,2.047,0.093,CHAR,2)
            s.put(u,2.042,-d,pitch,0.054,0.096,CHAR,2)
            s.put(u,2.401,-d+0.141,pitch-0.159,0.262,0.176,dye,5,1)
            for i in [-1,1]:
                var t=u+Float32(i)*1.403
                s.put(t,1.501,-d+0.146,0.351,2.064,0.223,dye,5,9)
            # Objects visible on both sides. Lamps above the worktop.
            s.put(u,2.622,-d+1.019,0.023,0.817,0.023,CHAR,2)
            s.put(u,2.101,-d+1.019,0.384,0.266,0.384,0xAD7842,2,4)
            s.put(u,1.984,-d+1.019,0.234,0.091,0.227,0xFFDD9A,4,11)
            warm(s,u,1.878,-d+1.019,1.368)
            if j==1 or j==3:
                s.put(u+0.269,1.244,-d+2.161,0.447,0.071,0.458,CHAR,2,1)
                s.put(u+0.269,1.417,-d+2.161,0.392,0.266,0.092,0x4C4237,2,1,0,0.219)
                s.put(u+0.269,1.423,-d+2.1,0.344,0.212,0.014,0x403F3D,21,1,0,0.219)
        else:
            s.put(u,1.511,-d,pitch,2.232,0.176,0x714D34,19)
            s.put(u,1.509,-d-0.095,pitch-0.318,1.979,0.048,0x614332,10)
            # Wood and steel garden screen with wall-wash sconces.
            for m in range(14):
                s.put(u+Float32(m)*0.196-1.273,1.498,-d-0.148,0.123,1.932,0.086,0x805438 if m%3 else 0x714931,1)
            s.put(u,1.646,-d-0.218,0.154,0.52,0.198,0x292521,2,1)
            s.put(u,1.652,-d-0.325,0.139,0.353,0.092,0xF7CE82,4,1)
            warm(s,u,1.596,-d-0.536,0.938)
            for shelf in range(4):
                var y=0.765+Float32(shelf)*0.461
                s.put(u,y,-d+0.237,pitch-0.408,0.046,0.42,0x503931,1)
                s.put(u,y-0.024,-d+0.312,pitch-0.512,0.015,0.034,0xFFE1A6,4)
                for n in range(9):
                    var h=0.19+rnd(j*41+n*273+shelf*17)*0.196
                    var tint=0x6E937C if n%3==0 else 0xA77753 if n%3==1 else 0xCFB78F
                    var p=u+Float32(n-4)*0.291
                    var key=(shelf*7+n*13+j*23+k*29)%11
                    if k%3!=0:
                        s.put(p,y+h/2+0.025,-d+0.283,0.218,h,0.228,tint,5,7)
                    elif key<4:
                        # Individually sealed, folded paper coffee bags.
                        var ink=0x306257 if key==1 else 0x74352A if key==2 else 0x4B3020
                        s.put(p,y+h/2+0.025,-d+0.296,0.21,h,0.153,ink,5,7)
                        s.put(p,y+h+0.026,-d+0.296,0.20,0.028,0.074,tint,1,1)
                        s.put(p,y+0.026+h*0.596,-d+0.375,0.153,h*0.448,0.008,0xEDDCB9,5,1)
                        s.put(p,y+0.026+h*0.606,-d+0.379,0.051,0.051,0.012,ink,1,2,0,PI/2)
                    elif key<7:
                        # Stacks of clean porcelain and inverted espresso cups.
                        for level in range(3+key%3):
                            s.put(p,y+0.041+Float32(level)*0.029,-d+0.307,0.236,0.038,0.236,0xF4EDDA,40,23)
                        s.put(p,y+0.07+Float32(3+key%3)*0.029,-d+0.307,0.125,0.112,0.125,tint,40,4)
                    elif key<9:
                        s.put(p,y+0.025+h/2,-d+0.281,0.189,h,0.189,tint,40,2)
                        s.put(p,y+0.028+h,-d+0.281,0.203,0.032,0.203,0x8D623F,1,2)
                        s.put(p,y+0.054+h,-d+0.281,0.045,0.029,0.045,0xA57943,2,3)
                    else:
                        s.put(p,y+h/2+0.025,-d+0.283,0.214,h,0.221,tint,40,20)

        for side in [-1,1]:
            var v=u+Float32(side)*(pitch/2-0.038)
            s.put(v,1.5,-d,0.076,3,0.23,0x413932,2)
        s.put(u,2.674,-d-0.262,0.119,0.224,0.121,0xFFDC9F,4,2)
        warm(s,u,2.579,-d-0.438,0.891)


def trellis(mut s:Set,x:Float32,z:Float32,width:Float32):
    # Slatted planting screens are self-supporting. They terminate the court
    # without closing the through paths at the east and west ends.
    s.solid(x,0.284,z,width,0.582,0.753,0x927759,3,1)
    s.put(x,0.572,z,width+0.071,0.079,0.787,0xB89B76,28,1)
    s.put(x,0.636,z,width+0.102,0.09,0.739,SNOW,11,7)
    for i in range(3):
        var u=x+(width-0.093)*Float32(i-1)/2
        s.put(u,1.407,z-0.266,0.09,1.706,0.099,0x544334,1)
        s.put(u,2.268,z-0.266,0.126,0.052,0.143,BRONZE,2,1)
    for j in range(9):
        s.put(x,0.854+Float32(j)*0.163,z-0.216,width,0.053,0.052,0x826046,1)
    for j in range(33):
        var theta=Float32(j)*2.39996
        var u=x+(Float32(j)/33-0.489)*width
        var length=0.393+0.884*rnd(j*147+9)+0.371*sin(theta*0.393)
        var tip=Vec3(u+0.159*sin(theta),0.647+length,z-0.079)
        s.rod(Vec3(u,0.598,z+0.049),tip,0.014,0x4F482D,33)
        for i in range(3):
            var a=theta+Float32(i)*1.692
            var h=0.67+Float32(i)*length*0.357
            s.put(u+0.064*sin(a),h,z+0.051*cos(a),0.611,0.683,0.376,0x4C7532,30,16,0.583*sin(a),0.351,0.616,0.659)
        if j%3==0:
            s.put(tip.x,tip.y-0.03,tip.z,0.177,0.163,0.133,0xEFEEE6 if j%2 else 0xE194A9,33,27,theta,0.886)
    s.put(x,2.216,z-0.255,width,0.073,0.119,0x65503E,1)
    s.put(x,2.301,z-0.255,width,0.098,0.121,SNOW,11,7)


def outskirts(mut s:Set):
    valley(s)
    for j in [-1,1]:
        var a=Float32(j)
        # Recessed retaining wall and planting boundary outside the pedestrian area.
        s.put(47.374*a,0.336,0.214,0.488,0.812,58.416,0x72614F,3)
        s.put(47.374*a,0.772,0.214,0.552,0.08,58.53,0x988976,28)
        s.put(47.374*a,0.867,0.214,0.591,0.138,58.551,SNOW,11)
        for k in range(23):
            var z=Float32(k-11)*2.463
            var height=0.612+0.987*rnd(k*117+j)
            for m in range(5):
                var theta=2.4*Float32(m)
                s.put(a*47.672+sin(theta)*0.383,0.792+height*0.29,z+cos(theta)*0.403,1.795,height*1.47,1.164,0x5E7547,30,16,theta,0.374,0.41,0.622)


def end_elevation(mut s:Set,x:Float32,z:Float32,a:Float32,count:Int,length:Float32):
    # Finish the exposed end of a residential wing. The screen and metal
    # flashings stop outside the suite envelope, including at upper landings.
    var h=Float32(count)*3.2
    var y=h/2-0.048
    s.put(x+a*0.063,y,z,0.117,h+0.129,length-0.064,0x5E493D,19)
    for j in range(3):
        var v=z+Float32(j-1)*(length/2-0.287)
        s.put(x+a*0.189,y,v,0.331,h+0.095,0.582,0x8A4634,10)
        s.put(x+a*0.202,h+0.074,v,0.423,0.151,0.692,0x695849,2)
        s.put(x+a*0.202,h+0.178,v,0.445,0.086,0.723,SNOW,11)
    for row in range(count):
        var level=Float32(row)*3.2
        var mid=level+1.581
        var n=2 if length<9 else 4
        var span=(length-1.342)/Float32(n)
        s.put(x+a*0.174,level+3.06,z,0.212,0.251,length,0x353235,1)
        s.put(x+a*0.177,level+0.141,z,0.231,0.284,length,0x685A46,3)
        for j in range(n):
            var v=z+(Float32(j)-Float32(n-1)/2)*span
            var key=(j+row*3+Int(x*3+150))%7
            var w=span*(0.554+0.031*Float32((3*row+j)%5))
            s.put(x+a*0.164,mid,v,0.132,1.919,w+0.199,CHAR,2)
            s.put(x+a*0.236,mid,v,w,1.774,0.023,0xA7927A if (j+row)%4 else 0x5F6266,16,0,PI/2)
            s.put(x+a*0.26,mid,v,0.092,1.811,0.049,0x3B312C,2)
            s.put(x+a*0.282,mid-0.989,v,0.421,0.122,w+0.338,0xA3886E,28,1)
            s.put(x+a*0.274,mid+1.046,v,0.346,0.137,w+0.314,0x483933,2,1)
            s.put(x+a*0.282,mid-0.896,v,0.419,0.091,w+0.344,SNOW,11,7)
            if key==0 or key==3:
                # Hood and thin raking props over the longer window bays.
                s.put(x+a*0.442,mid+1.139,v,0.91,0.129,w+0.671,0x55544A,2,0,0,0,-a*0.197)
                s.put(x+a*0.442,mid+1.218,v,0.923,0.092,w+0.68,SNOW,11,0,0,0,-a*0.197)
                for n in [-1,1]:
                    s.put(x+a*0.462,mid+0.867,v+Float32(n)*(w/2+0.099),0.687,0.091,0.109,0x583C2A,1,0,0,0,a*0.475)
            elif key==1 or key==2:
                for n in [-1,1]:
                    var u=v+Float32(n)*(w/2+0.232)
                    s.put(x+a*0.179,mid,u,0.125,1.874,0.282,0x394744 if key==1 else 0x754933,19)
                    for k in [-1,1]:
                        s.put(x+a*0.249,mid+Float32(k)*0.628,u,0.026,0.059,0.277,CHAR,2)
            elif key==4:
                s.put(x+a*0.332,mid-0.697,v,0.358,0.339,w*0.873,0x5B422D,1)
                s.put(x+a*0.373,mid-0.511,v,0.347,0.102,w*0.9,SNOW,11)
                for n in range(7):
                    var u=v+(Float32(n)-3)*w*0.114
                    s.put(x+a*0.397,mid-0.473,u,0.384,0.511,0.392,0x566738,30,16,Float32(n)*2.4,0.703,0.221,0.441)
                    s.put(x+a*0.427,mid-0.388,u,0.247,0.197,0.257,0xBD6D6B if n%2 else 0xEACDAB,33,11)
            else:
                s.put(x+a*0.267,mid+0.315,v,0.082,0.07,w,0x3B312C,2)
                for n in [-1,1]:
                    s.put(x+a*0.256,mid+0.612,v+Float32(n)*w*0.26,0.061,0.559,0.047,0x3B312C,2)
    for j in [-1,1]:
        var v=z+Float32(j)*(length/2-0.287)
        s.put(x+a*0.362,1.87,v,0.167,0.554,0.177,CHAR,2,1)
        s.put(x+a*0.448,1.87,v,0.095,0.362,0.133,0xFFDE9B,4,1)
        warm(s,x+a*0.744,1.834,v,1.217)
    s.block(x+a*0.196,z,0.403,length)


def bicycle(mut s:Set,x:Float32,z:Float32,paint:Int):
    # Leaning city bicycle, tethered to a bent steel hoop at the kerb.
    s.at(x,0,z)
    s.block(0,0,1.874,0.698)
    var axle=Float32(0.346)
    var rear=Vec3(-0.559,axle,0)
    var front=Vec3(0.56,axle,0)
    var saddle=Vec3(-0.214,0.785,0)
    var stem=Vec3(0.376,0.772,0)
    var crank=Vec3(-0.061,0.311,0)
    for j in [-1,1]:
        var u=Float32(j)*0.559
        s.put(u,axle,0,0.687,0.192,0.687,0x272726,5,6,0,PI/2)
        s.put(u,axle,0,0.634,0.072,0.634,0xAAA699,2,6,0,PI/2)
        s.put(u,axle,0,0.069,0.144,0.069,CHAR,2,10,0,PI/2)
        for k in range(12):
            var turn=Float32(k)*PI/12
            var p=Vec3(0.301*cos(turn),0.301*sin(turn),0)
            var center=Vec3(u,axle,0)
            s.rod(center-p,center+p,0.005,0x8E867C)
        var v=Float32(j)*0.053
        s.rod(rear+Vec3(0,0,v),saddle,0.023,paint)
        s.rod(rear+Vec3(0,0,v),crank,0.027,paint)
        s.rod(front+Vec3(0,0,v),stem,0.03,0x393834)
        s.rod(Vec3(Float32(j)*0.322,0,-0.183),Vec3(Float32(j)*0.322,0.794,-0.183),0.051,0x554B41)
        s.put(Float32(j)*0.322,0.022,-0.183,0.126,0.045,0.129,0x554B41,2,2)
    s.rod(Vec3(-0.322,0.794,-0.183),Vec3(0.322,0.794,-0.183),0.051,0x554B41)
    s.rod(crank,saddle,0.046,paint)
    s.rod(crank,stem,0.048,paint)
    s.rod(saddle,stem,0.036,paint)
    s.rod(saddle,Vec3(-0.261,0.927,0),0.03,CHAR)
    s.rod(stem,Vec3(0.347,0.976,0),0.029,CHAR)
    s.rod(Vec3(0.347,0.976,-0.268),Vec3(0.347,0.976,0.268),0.031,CHAR)
    s.put(-0.231,0.947,0,0.27,0.064,0.161,0x6C422A,5,8)
    s.put(-0.061,0.311,0.062,0.201,0.054,0.201,CHAR,2,12,0,PI/2)
    s.rod(Vec3(-0.559,axle,0.062),Vec3(-0.063,0.407,0.062),0.011,INK)
    s.rod(Vec3(-0.559,axle,0.062),Vec3(-0.063,0.221,0.062),0.011,INK)
    for j in [-1,1]:
        var a=Float32(j)
        s.put(0.347,0.977,a*0.225,0.044,0.113,0.044,0x70442D,5,10,0,PI/2)
        s.rod(Vec3(-0.061,0.311,a*0.067),Vec3(-0.061+0.112*a,0.311+0.095*a,a*0.086),0.021,0x4C4847)
        s.put(-0.061+0.112*a,0.311+0.095*a,0.131*a,0.053,0.031,0.124,CHAR,2,1)
    s.at()


def leaf_litter(mut s:Set,x:Float32,z:Float32,y:Float32,k:Int):
    # A trace of shed leaves at the foot of each tree. Summer only.
    for i in range(24):
        var u=k*79+i*371
        var a=Float32(i)*2.4
        var r=0.756+rnd(u)*rnd(u+131)*1.518
        var size=0.041+0.046*rnd(u+2)
        var col=0x9E793A if i%3==1 else 0x6D763B if i%3==2 else 0xA19B49
        s.put(x+cos(a)*r,y,z+sin(a)*r*0.717,size*0.77,0.009,size*1.303,col,33,11,3.433*r,-0.053+0.179*rnd(u+4),0.167)


def canopy_trim(mut s:Set):
    # Bronze pilaster collars and a recessed, layered return along the
    # canopy ends. Sidelights and timber seats keep the entry path clear.
    for j in [-1,1]:
        var a=Float32(j)
        s.put(a*6.273,2.991,31.253,0.087,0.466,4.437,0x383335,2,1)
        s.put(a*6.293,3.173,31.261,0.096,0.043,4.462,0xA38759,2)
        s.put(a*6.293,2.792,31.261,0.096,0.038,4.462,0x937854,2)
        s.put(a*1.82,0.231,29.592,0.467,0.471,0.147,0xA49074,3,1)
        s.put(a*1.82,0.464,29.591,0.497,0.063,0.188,BRONZE,2,1)
        s.put(a*1.82,2.529,29.548,0.478,0.228,0.124,0x644A30,2,1)
        for n in range(4):
            s.put(a*(2.419+Float32(n)*0.813),2.713,29.742,0.041,0.085,0.687,0xA37548,2)
        var u=3.653*a
        # Attach each seat's ends to the planter. The clear central walk is 4.56 m.
        s.block(u,32.736,2.791,0.616)
        for n in [-1,1]:
            var v=u+Float32(n)*0.986
            s.put(v,0.221,32.734,0.083,0.411,0.484,0x352F2A,2,1)
            s.put(v,0.403,32.739,0.112,0.066,0.489,0x302E29,2,1)
        for n in range(4):
            var v=32.535+Float32(n)*0.118
            s.put(u,0.456,v,2.786,0.063,0.107,0x8C5635 if n%2 else 0x9B6845,1,1)
            for t in [-1,1]:
                s.put(u+Float32(t)*0.986,0.49,v,0.018,0.005,0.017,0xACA9A0,2,10)
        s.put(u,0.547,32.704,2.753,0.119,0.429,SNOW,11,7)
        s.put(u,0.36,32.941,2.036,0.019,0.021,0xFDD488,4)
        # Roadside curb and inlet channel, flush with the paving.
        s.put(a*4.682,-0.027,34.513,6.178,0.037,0.383,0x70665A,18)
        for k in range(7):
            s.put(a*(1.673+Float32(k)*0.984),-0.007,34.518,0.016,0.009,0.353,0x534A3B,1)
