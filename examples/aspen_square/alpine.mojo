"""Outlying lodges and forested foothills in the Aspen valley, in world space.

The public site occupies the existing collision envelope. Beyond the pavement
all buildings, hills, trees and screens remain three-dimensional scenery.
"""
from std.math import sin,cos,abs,sqrt,atan2
from flint.core.math import Vec3
from kit import Set, SNOW, CHAR, BRONZE, PI, rnd
from hillside import relief

comptime _hill=30
comptime _fir=31
comptime _gable=32


def ridge_fir(mut s:Set,x:Float32,y:Float32,z:Float32,h:Float32,k:Int):
    var spruce:List[Int]=[0x1D3E33,0x284935,0x345440,0x455D3E,0x254139,0x334737,0x2D443E]
    var w=h*(0.286+0.245*rnd(k*71+91))
    var tilt=0.069*(rnd(k*91+7)-0.5)
    s.put(x,y+h*0.486,z,w,h,w*0.908,spruce[abs(k)%7],50,_fir,Float32(k)*1.731,tilt,-tilt)


def moraine(mut s:Set):
    # The broad valleys align with the long street views. Adjacent skirts
    # overlap below grade, so no seams are exposed from high balconies.
    var stone:List[Int]=[0x7E824D,0x697044,0x747948,0x927F57,0x758757]
    for j in range(12):
        var t=Float32(j)*PI/6+0.072*(rnd(13*j+731)-0.5)
        var sn=sin(t)
        var cs=cos(t)
        var radius=95.719+10.334*rnd(j+842)
        var x=sn*radius
        var z=cs*radius
        var width=84.073+25.269*rnd(31*j+5)
        var depth=53.716+6.592*rnd(j*7+5)
        var height=Float32(10.448 if j==0 or j==6 else 13.237)+7.837*rnd(j*811+14)
        var base=Float32(-2.645)
        s.put(x,base+height/2,z,width,height,depth,stone[j%5],49,_hill,t)
        # Clustered saplings and broken tree line over the rocky gullies.
        # The shared relief sampler keeps trunks rooted in the actual mesh.
        for cluster in range(12):
            var seed=j*1429+cluster*123
            var u0=(rnd(seed+612)-0.5)*0.783
            var v0=rnd(seed+715)*0.512-0.408
            var count=3+Int(rnd(seed+95)*5.6)
            for i in range(count):
                var k=seed+i*547
                var u=u0+(rnd(k+611)-0.5)*0.143
                var v=v0+(rnd(k+13)-0.5)*0.169
                var ground=base+height*relief(u,v)
                if ground< -0.643:
                    continue
                var a=x+cs*u*width+sn*v*depth
                var b=z-sn*u*width+cs*v*depth
                var h=3.13+4.018*rnd(k+2)
                ridge_fir(s,a,ground-0.577,b,h,k)


def _pitch_roof(mut s:Set,x:Float32,y:Float32,z:Float32,w:Float32,d:Float32,slope:Float32,tint:Int,slate:Int):
    # Center the ridge over the wall, then extend the eaves while maintaining
    # the same physical pitch. Every gable is a closed triangular prism.
    var rise=d*0.5*slope
    s.put(x,y+rise/2,z,w,rise,d,tint,19,_gable)
    var run=d*0.5+0.531
    var length=run*sqrt(1+slope*slope)
    var center=y+rise-run*slope/2
    for n in [-1,1]:
        var side=Float32(n)
        var v=z+side*run/2
        var turn=side*atan2(slope,1)
        s.put(x,center,v,w+1.173,0.231,length+0.072,slate,2,0,0,turn)
        s.put(x,center+0.176,v,w+1.177,0.142,length+0.079,SNOW,11,0,0,turn)
        s.put(x,y-slope*0.531-0.05,z+side*run,w+1.237,0.216,0.134,0x46382B,1)
        for a in [-1,1]:
            s.put(x+Float32(a)*(w/2+0.556),center-0.082,v,0.13,0.314,length+0.193,0x664936,1,0,0,turn)
    s.put(x,y+rise+0.092,z,w+1.222,0.148,0.296,0x373E41,2)
    s.put(x,y+rise+0.214,z,w+1.239,0.132,0.336,SNOW,11)


def _sash(mut s:Set,x:Float32,y:Float32,z:Float32,a:Float32,w:Float32,h:Float32,k:Int,trim:Int):
    # Individual deep sills return below the wood-clad window jambs.
    var light=rnd(79*k+374)
    var glass=0xFFCD8C if light>0.71 else 0xA67955 if light>0.356 else 0x454956
    s.put(x+a*0.039,y,z,0.136,h+0.243,w+0.232,trim,1)
    s.put(x+a*0.114,y,z,w,h,0.028,glass,16,0,PI/2)
    s.put(x+a*0.153,y-h/2-0.095,z,0.413,0.137,w+0.447,0xA68C72,3)
    s.put(x+a*0.157,y+h/2+0.113,z,0.273,0.181,w+0.377,trim,1)
    s.put(x+a*0.277,y-h/2+0.021,z,0.177,0.112,w+0.417,SNOW,11)
    if k%3==0:
        for side in [-1,1]:
            s.put(x+a*0.138,y,z+Float32(side)*(w/2+0.279),0.112,h+0.049,0.301,0x3E4B41 if k%2 else 0x745143,19)


def _veranda(mut s:Set,x:Float32,z:Float32,a:Float32,d:Float32,k:Int):
    # Cantilevered balcony over a sheltered ground-level stoop.
    s.put(x+0.804*a,3.201,z,1.847,0.231,d+0.367,0x5F4331,1)
    s.put(x+0.837*a,0.253,z,1.851,0.512,d+0.38,0x83705A,3)
    s.put(x+1.961*a,0.159,z,0.471,0.331,1.951,0xAD947C,28)
    s.put(x+2.347*a,0.068,z,0.391,0.16,2.093,0xA38C76,28)
    for side in [-1,1]:
        var v=z+Float32(side)*(d/2-0.079)
        var u=x+a*1.536
        s.put(u,3.097,v,0.17,5.894,0.17,0x65452F,1)
        s.put(u,0.874,v,0.427,1.26,0.419,0x867560,3)
        s.put(u,1.431,v,0.471,0.133,0.472,0xAB8D6E,28)
        s.put(u,2.966,v,0.264,0.283,0.256,0x372F26,1)
        s.put(u,3.251,v,0.286,0.172,0.288,0x423D33,2)
        for row in range(2):
            var y=2.926+Float32(row)*2.776
            s.rod(Vec3(u,y-0.621,v),Vec3(u,y,v-Float32(side)*0.687),0.119,0x513421,1)
        s.put(x+a*0.781,4.137,v,1.565,0.11,0.115,0x885536,1)
        for j in range(5):
            s.put(x+a*(0.238+0.293*Float32(j)),3.701,v,0.044,0.82,0.051,CHAR,2)
    s.put(x+1.549*a,4.139,z,0.118,0.114,d+0.017,0x8E6647,1)
    s.put(x+1.549*a,4.223,z,0.138,0.091,d+0.047,SNOW,11)
    s.put(x+1.549*a,3.386,z,0.083,0.087,d+0.017,CHAR,2)
    if k%4==1 or k%4==3:
        for j in range(4):
            s.put(x+1.548*a,3.47+Float32(j)*0.181,z,0.074,0.108,d-0.117,0x775039,1)
        for j in [-1,1]:
            s.put(x+1.558*a,3.748,z+d*Float32(j)/6,0.133,0.746,0.152,0x45352A,1)
    else:
        var count=Int(d/0.195)
        for j in range(1,count):
            var v=z+d*(Float32(j)/Float32(count)-0.5)
            s.put(x+1.549*a,3.748,v,0.036,0.722,0.045,CHAR,2)
    for n in range(6):
        s.put(x+0.864*a,3.013,z+d*(Float32(n)/5-0.5),1.875,0.16,0.156,0x674935,1)
    s.put(x+0.772*a,2.728,z,0.054,0.769,0.054,0x422E25,2,10)
    s.put(x+0.772*a,2.389,z,0.329,0.376,0.329,0xFFDBA5,4,5)
    s.put(x+0.772*a,2.588,z,0.372,0.101,0.376,0x423730,1)
    if k%3==0 or k%5==1:
        # Standing-seam shed with exposed ends instead of a nested gable.
        s.put(x+1.157*a,5.991,z,2.497,0.174,d+0.843,0x40474B,2,0,0,0,-a*0.079)
        s.put(x+1.157*a,6.124,z,2.507,0.141,d+0.849,SNOW,11,0,0,0,-a*0.079)
        s.put(x+2.381*a,5.832,z,0.121,0.242,d+0.901,0x4E392C,1)
        for j in range(7):
            s.put(x+1.112*a,5.824,z+d*(Float32(j)/6-0.5),2.419,0.143,0.119,0x704D34,1,0,0,0,-a*0.079)
    else:
        _pitch_roof(s,x+0.914*a,5.951,z,1.861,d+0.225,0.587,0x795037,0x474145)
        s.put(x+a*2.046,6.118,z,0.125,0.136,d+0.201,0x423B30,1)
        s.put(x+a*2.047,6.412,z,0.15,0.75,0.138,0x543625,1)
    if k%2==0:
        s.put(x+a*1.68,3.879,z,d*0.061,0.239,d*0.71,0x594535,1)
        s.put(x+a*1.68,4.039,z,d*0.065,0.142,d*0.719,SNOW,11)
        for j in range(8):
            var v=z+(Float32(j)-3.5)*d*0.089
            s.put(x+a*1.762,4.031,v,0.541,0.723,0.881,0x536942,30,16,1.61+sin(v),0.433,0.323,0.49)
            s.put(x+a*1.762,4.183,v,0.431,0.229,0.386,0xAB4F49 if j%3 else 0xECDEAB,33,11)


def _cross_roof(mut s:Set,x:Float32,h:Float32,z:Float32,w:Float32,d:Float32,pitch:Float32,trim:Int,slate:Int):
    # Turning the ridge 90 degrees presents the eaves and their copper
    # gutter to the street. Closed gables return down each side lane.
    var rise=w/2*pitch
    var span=w/2+0.518
    var length=span*sqrt(1+pitch*pitch)
    var y=h+rise-span*pitch/2
    s.put(x,h+rise/2,z,d,rise,w,trim,19,_gable,PI/2)
    for j in [-1,1]:
        var a=Float32(j)
        var turn=atan2(pitch,1)*a
        var u=x+a*span/2
        s.put(u,y,z,d+0.831,0.221,length+0.062,slate,2,0,PI/2,turn)
        s.put(u,y+0.167,z,d+0.839,0.144,length+0.067,SNOW,11,0,PI/2,turn)
        s.put(x+a*span,h-pitch*0.518-0.123,z,0.201,0.222,d+0.893,trim,1)
        s.put(x+a*(span+0.083),h-pitch*0.518-0.043,z,0.153,0.124,d+0.936,0x4A5148,2)
        for k in range(10):
            var v=z+d*(Float32(k)/9-0.5)
            s.put(x+a*(w/2+0.177),h-0.352,v,0.673,0.163,0.146,trim,1)
        for n in [-1,1]:
            s.put(u,y-0.094,z+Float32(n)*(d/2+0.401),0.192,0.338,length+0.114,trim,1,0,PI/2,turn)
    s.put(x,h+rise+0.127,z,0.246,0.191,d+0.909,0x444749,2)


def _lodge_roof(mut s:Set,x:Float32,h:Float32,z:Float32,w:Float32,d:Float32,a:Float32,pitch:Float32,tint:Int,trim:Int,slate:Int,k:Int):
    var face=x+a*w/2
    var form=k%5
    if form==0 or form==3:
        _cross_roof(s,x,h,z,w,d,pitch*0.762,trim,slate)
        if form==0:
            # Paired dormers over the corner rooms.
            for side in [-1,1]:
                var v=z+Float32(side)*d*0.285
                var u=face-a*0.971
                s.put(u,h+0.497,v,2.041,1.117,1.994,tint,19)
                _sash(s,face+a*0.048,h+0.542,v,a,1.327,0.655,k,trim)
                _pitch_roof(s,u,h+1.051,v,2.041,2.001,0.579,tint,slate)
    elif form==1:
        # A restrained flat-roofed masonry house with a deep eave and
        # recessed clerestory. The beam over the facade returns at both ends.
        s.put(x,h+0.062,z,w+1.287,0.362,d+0.769,trim,1)
        s.put(x,h+0.309,z,w+1.359,0.146,d+0.845,slate,2)
        s.put(x,h+0.434,z,w+1.387,0.177,d+0.877,SNOW,11)
        s.put(x+a*0.538,h+0.841,z,w*0.546,1.118,d*0.632,tint,19)
        s.put(x+a*0.538,h+1.465,z,w*0.546+0.613,0.216,d*0.632+0.722,slate,2)
        s.put(x+a*0.538,h+1.638,z,w*0.546+0.633,0.174,d*0.632+0.741,SNOW,11)
        for j in range(4):
            var v=z+(Float32(j)-1.5)*d*0.147
            _sash(s,x+a*(w*0.273+0.547),h+0.91,v,a,d*0.127,0.602,k+j,trim)
    else:
        _pitch_roof(s,x,h,z,w,d,pitch,tint,slate)
        if form==2:
            _sash(s,face,h+0.582,z,a,1.342,0.788,k,trim)
            var exposed=d*pitch/2
            for n in [-1,1]:
                var side=Float32(n)
                var len=d*0.471
                var rise=0.961*exposed
                var v=z+side*len/2
                s.put(face+a*0.167,h+rise/2-0.034,v,0.214,0.188,sqrt(len*len+rise*rise),trim,1,0,0,side*atan2(rise,len))
                s.put(face+a*0.198,h+0.319,z+side*d*0.278,0.157,0.91,0.173,trim,1)
        else:
            s.put(face+a*0.112,h+0.186,z,0.193,0.157,d-0.748,trim,1)
            for j in range(5):
                var v=z+(Float32(j)-2)*0.294
                var height=d*0.5*pitch-0.338-abs(v-z)*pitch
                s.put(face+0.074*a,h+0.115+height/2,v,0.173,height,0.121,trim,1)


def _lodge(mut s:Set,x:Float32,z:Float32,a:Float32,k:Int):
    var cladding:List[Int]=[0x75513C,0x936451,0x6F6D60,0x5F4531,0x98765B,0x7E644B,0x7A5141,0x524237]
    var tint=cladding[k%8]
    var trim=0x443A32 if k%3==0 else 0x302B26 if k%3==1 else 0x604332
    var stone=0x997D61 if k%3 else 0x80644C
    var slate=0x474648 if k%2 else 0x38474A
    var w=9.539+1.751*rnd(k*101+64)
    var d=9.381+1.61*rnd(k*641+767)
    var h=Float32(9.012 if k%4==3 else 6.289+0.306*rnd(k+108))
    var front=x+a*w/2
    var pitch=0.357+0.329*rnd(k*101+281)
    s.put(x,0.587,z,w+0.197,1.629,d+0.246,stone,3)
    s.put(x,(h+1.296)/2,z,w,h-1.296,d,tint,10 if k%4==1 else 19)
    s.put(x,1.376,z,w+0.277,0.136,d+0.333,0xAD8869,28)
    s.put(x,3.185,z,w+0.364,0.263,d+0.332,trim,1)
    s.put(x,h-0.244,z,w+0.337,0.211,d+0.313,trim,1)
    _lodge_roof(s,x,h,z,w,d,a,pitch,tint,trim,slate,k)
    # Glazed timber door and covered porch.
    s.put(front+a*0.063,1.691,z,0.143,2.436,1.604,0x5C3725,19)
    s.put(front+a*0.141,2.004,z,1.016,1.039,0.039,0xB79057,16,0,PI/2)
    s.put(front+a*0.196,1.47,z+0.623,0.106,0.462,0.048,BRONZE,2)
    _veranda(s,front,z,a,4.139+0.68*rnd(k*83+56),k)
    for n in [-1,1]:
        var side=Float32(n)
        var v=z+side*(d*0.5-0.151)
        # Running bargeboards and stone quoins wrap all four corners.
        for edge in [-1,1]:
            s.put(x+Float32(edge)*(w*0.5-0.024),h/2,v,0.341,h,0.348,trim,1)
        s.put(front+a*0.121,1.092,v,0.511,2.19,0.559,stone,3)
        s.put(front+a*0.121,2.137,v,0.566,0.104,0.586,0x9C8467,28)
        var dx=front+a*0.086
        var center=z+side*d*0.333
        for row in range(3 if h>8 else 2):
            var y=1.923+2.76*Float32(row)
            _sash(s,dx,y,center,a,1.643,1.699,k+row*7+n,trim)
            if n>0 and row!=0:
                _sash(s,front,y,z,a,2.087,1.888,k+row*11,trim)
            # Full outer returns are visible along the side streets.
            for ix in range(3):
                var px=x+w*Float32(ix-1)*0.299
                var pz=z+side*(d*0.5+0.059)
                s.put(px,y,pz,1.766,1.941,0.144,trim,1)
                s.put(px,y,pz+side*0.08,1.567,1.712,0.031,0xE2AF72 if (ix+n+k+row)%4 else 0x474546,16)
                s.put(px,y-0.969,pz,2.034,0.104,0.324,0x9A8068,3)
    if k%3!=0:
        _oriel(s,front,z+Float32(1 if k%2 else -1)*d*0.347,a,4.661,tint,trim)
    _lodge_garden(s,front,z,a,d,k)
    var stack=x-0.177*a*w
    var vent=z+d*0.276
    s.put(stack,h+0.813,vent,0.981,4.107,1.297,stone,3)
    s.put(stack,h+2.849,vent,1.119,0.152,1.481,trim,2)
    s.put(stack,h+3.011,vent,1.157,0.185,1.488,SNOW,11)


def valley(mut s:Set):
    moraine(s)
    for n in [-1,1]:
        var a=Float32(n)
        for i in range(7):
            var z=Float32(i-3)*12.892+0.629+1.129*rnd(i*97+n)
            var x=a*(60.241+rnd(i*73+n)*3.987+Float32(4.067 if i==0 or i==6 else 0.0))
            _lodge(s,x,z,-a,17*n+24+i)
        # Individual woods on the far side of the retail block, at three
        # distinct depths. A few taller crowns break the roof line.
        for k in range(48):
            var x=(rnd(k*196+n)*2-1)*60.281
            var z=a*(56.37+rnd(k*167+n)*13.491)
            var h=5.683+rnd(k*31+n)*10.479
            ridge_fir(s,x,-0.173,z,h,k*53+n)
        # Each forest bank rises out of an unbroken valley floor.
        s.put(a*77.279,-0.267,1.118,42.517,0.353,109.356,0x6D754E,49)
        s.put(0,-0.321,a*67.781,158.618,0.367,36.734,0x707542,49)
        for k in range(19):
            var v=Float32(k)*4.518-40.727
            ridge_fir(s,a*(66.743+rnd(k)*4.648),-0.182,v,6.173+8.68*rnd(k*39+n),k*183+n)


def _lodge_garden(mut s:Set,x:Float32,z:Float32,a:Float32,d:Float32,k:Int):
    # Dry stone terraces, a paved entry and a mixture of groundcover and
    # alpine trees. Tread depth and approach stop at the verge of the road.
    s.put(x+2.931*a,0.014,z,5.914,0.091,d+0.583,0x857969,18)
    s.put(x+3.729*a,0.099,z,3.068,0.096,2.067,0xA49985,3)
    for n in [-1,1]:
        var side=Float32(n)
        var u=x+a*(4.693+0.216*sin(Float32(k+n)))
        var v=z+side*(d/4+0.771)
        var length=d/2-1.374
        s.put(u,0.344,v,1.177,0.675,length,0x877258,3)
        s.put(u,0.689,v,1.263,0.121,length+0.119,0xA89876,28)
        s.put(u,0.791,v,1.279,0.153,length+0.137,SNOW,11,7)
        s.put(u,0.771,v-side*length/2,0.387,1.564,0.389,0x896E52,3)
        s.put(u,1.552,v-side*length/2,0.487,0.136,0.487,0x4D463B,2)
        s.put(u,1.738,v-side*length/2,0.191,0.264,0.191,0xFCD086,4)
        s.put(u,1.913,v-side*length/2,0.322,0.073,0.325,CHAR,2)
        var oak=u-a*1.584
        var knot=v+0.707*side
        var height=2.393+2.116*rnd(83*k+n)
        s.put(oak,height*0.432,knot,0.157,height*0.843,0.156,0x765C42,1,10)
        s.put(oak,height*0.487,knot,2.24,height,2.179,0x344B38,17,_fir,Float32(17*n+k),0,0,1)
        for i in range(11):
            var turn=Float32(i)*2.399
            var arm=0.322+0.594*rnd(12*k+i)
            var leaf=0.588+0.781*rnd(i*173+k)
            var crown=height*(0.629+rnd(i*41+n)*0.361)
            var head=Vec3(oak+arm*sin(turn),crown,knot+arm*cos(turn))
            s.rod(Vec3(oak,crown*0.577,knot),head,0.044,0x65452C,31)
            for j in range(2):
                var theta=turn+Float32(j)*2.482
                s.put(head.x+0.13*sin(theta),head.y+0.19*cos(theta),head.z+0.177*cos(theta),leaf*1.607,leaf*1.674,leaf,0x516C35,30,16,theta,0.663,0.302,0.48)
        for j in range(9):
            var t=Float32(j)*2.399
            var offset=(Float32(j)/8-0.499)*(length-0.317)
            s.put(u+0.164*sin(t),0.963,v+offset,0.889,0.591+0.478*rnd(j+k*91),0.921,0x567738,30,16,t,0.675,0.137,0.518)
            s.put(u+0.219*cos(t),1.197+0.271*rnd(n+j),v+offset,0.342,0.224,0.283,0xCC9361 if k%2 else 0x8F4755,33,11)
    for j in range(6):
        s.put(x+a*(2.568+Float32(j)*0.483),0.149,z,0.016,0.008,2.087,0x69594D,1)


def _oriel(mut s:Set,x:Float32,z:Float32,a:Float32,y:Float32,tint:Int,trim:Int):
    # Projected reading bays are fully enclosed on both sides.
    s.put(x+0.42*a,y,z,0.826,2.616,2.421,tint,19)
    s.put(x+0.624*a,y-1.224,z,1.482,0.339,2.723,0x8E7659,3)
    _sash(s,x+0.819*a,y,z,a,1.973,1.789,2,trim)
    for n in [-1,1]:
        var side=Float32(n)
        s.put(x+0.458*a,y,z+side*1.222,0.668,1.936,0.069,trim,1)
        s.put(x+0.458*a,y,z+side*1.263,0.557,1.762,0.041,0xCCA465,16)
        s.put(x+0.837*a,y+0.012,z+side*1.209,0.128,2.49,0.113,0x5A412D,1)
    _pitch_roof(s,x+a*0.492,y+1.253,z,1.127,2.504,0.65,tint,trim)


def copper_roof(mut s:Set,h:Float32,w:Float32,i:Int,trim:Int):
    # Close all ends of the pitched roof and model the form that is seen
    # most often from the upper suites, its valley and roof furniture.
    var pitched=i%4==1 or i%4==2
    if pitched:
        s.put(0,h+0.753,-4.699,w,1.423,9.83,0x785339,19,_gable)
        s.put(0,h+1.504,-4.699,w+0.128,0.094,0.194,0x423A30,2)
        for k in range(13):
            var x=Float32(k-6)*w/13
            s.put(x,h+0.824,-2.223,0.031,0.028,5.159,0x584D43,2,0,0,0.287)
        var count=2 if i%4==2 else 1
        for j in range(count):
            var u=Float32(-0.247 if count==1 else -1.133)+2.865*Float32(j)
            s.put(u,h+0.589,-1.616,1.651,1.207,1.566,0x5A4436,19)
            s.put(u,h+0.803,-0.822,1.338,0.728,0.103,trim,2)
            s.put(u,h+0.797,-0.758,1.209,0.622,0.024,0xE3A663 if i%3 else 0x717079,16)
            s.put(u,h+1.442,-1.529,1.733,0.591,1.826,0x574536,19,_gable,PI/2)
            for side in [-1,1]:
                var a=Float32(side)
                s.put(u+a*0.502,h+1.411,-1.498,1.207,0.094,2.065,0x393F3F,2,0,0,0,-a*0.576)
                s.put(u+a*0.502,h+1.502,-1.498,1.215,0.126,2.072,SNOW,11,0,0,0,-a*0.576)
            s.put(u,h+0.423,-0.707,1.489,0.107,0.309,0x92785D,28)
    else:
        for n in [-1,1]:
            s.put(Float32(n)*(w/2-0.067),h+0.145,-4.592,0.153,0.381,9.875,trim,1)
            s.put(Float32(n)*(w/2-0.067),h+0.343,-4.592,0.178,0.087,9.91,0x92816C,2)
        s.put(1.654,h+0.263,-3.074,2.774,0.393,1.847,0x625343,1)
        s.put(1.654,h+0.547,-3.074,2.882,0.061,1.943,0x344357,21,0,0,0.126)
        s.put(1.654,h+0.622,-3.074,2.923,0.113,1.958,SNOW,11,0,0,0.126)
        for j in range(5):
            s.put(1.654+Float32(j-2)*0.705,h+0.602,-3.074,0.046,0.053,1.964,trim,2,0,0,0.126)
    for j in range(2):
        var u=Float32(j)*0.313-2.621
        s.put(u,h+1.491,-1.712,0.237,0.413,0.236,0x81402B,10,10)
        s.put(u,h+1.701,-1.712,0.283,0.099,0.288,0x734229,2,10)
        s.put(u,h+1.753,-1.712,0.181,0.044,0.181,0x342D29,1,10)
