"""Finishing carpentry and service objects for the ground-floor public rooms."""
from std.math import sin, cos
from kit import Set, LINEN, WALNUT, EBONY, BRONZE, CHAR, PI, rnd
from interior import art, warm
from atelier import vessel, book, latte, votive


def urn(mut s:Set,x:Float32,y:Float32,z:Float32,c:Int):
    # Insulated porcelain service carafe with a formed neck and a loop handle.
    s.put(x,y+0.092,z,0.118,0.184,0.118,c,40,20)
    s.put(x,y+0.176,z,0.072,0.045,0.072,BRONZE,2,2)
    s.put(x,y+0.209,z,0.081,0.024,0.081,CHAR,2,1)
    s.put(x-0.063,y+0.124,z,0.093,0.022,0.118,c,40,12,0,PI/2)


def coffeehouse(mut s:Set,mid:Float32,west:Bool):
    s.at(mid,0,29.2)
    var hue=0x3E5247 if west else 0x584035
    # Oak wainscot, picture rail and an illuminated local art collection.
    for side in [-1,1]:
        var a=Float32(side)
        s.put(a*8.213,0.514,-9.208,0.057,1.028,18.217,hue,19)
        for y in [0.098,0.932,2.869]:
            s.put(a*8.156,Float32(y),-9.208,0.067,0.057,18.203,BRONZE if y<1 else WALNUT,2 if y<1 else 1,1)
        for j in range(24):
            s.put(a*8.179,0.512,-0.611-Float32(j)*0.746,0.033,0.779,0.045,WALNUT,1,1)
        for j in range(4):
            var t=Float32(j)
            var z= -9.035-2.442*t
            s.put(a*8.194,1.931,z,0.061,1.82,2.394,0xCCB490 if west else 0xA78262,1)
            art(s,a*8.12,1.859,z,1.517,1.132,2+j+(3 if side>0 else 0),-a)
            s.put(a*7.988,2.611,z,0.092,0.071,1.167,BRONZE,2,1)
            s.put(a*7.985,2.578,z,0.063,0.024,1.049,0xFFDEB2,4)
            if j%2==1:
                warm(s,a*7.689,2.411,z,1.36)
        s.put(a*8.017,2.797,-9.208,0.319,0.324,18.272,WALNUT,19)
        s.put(a*7.842,2.747,-9.208,0.061,0.041,18.073,0xF5D6A8,4)
    for i in range(5):
        s.put(0,2.906,-1.479-3.78*Float32(i),15.771,0.156,0.263,0x745236,19,1)
    # The countertop is at 1.213 m. All service pieces sit on its stone lip.
    var y=Float32(1.213)
    var z=Float32(-16.145)
    for i in range(19):
        s.put(Float32(i-9)*0.587,0.61,z+0.444,0.546,0.906,0.047,hue,1,1)
    for i in range(2):
        s.put(0,0.124+Float32(i)*0.967,z+0.481,11.182,0.043,0.045,BRONZE,2,1)
    for i in [-1,1]:
        var x=Float32(i)*3.641
        vessel(s,x+0.61,y,z,1.438,5+i)
        urn(s,x-0.351,y,z,0xD6B389)
        for j in range(4):
            latte(s,x-0.243+0.209*Float32(j),y,z+0.261,1,0xEEE0BD)
        book(s,x+0.189,y,z-0.174,1.15,0.12,hue,2)
    # Brass brewing machine and ceramic demitasses.
    s.put(-1.92,1.247,z,1.168,0.068,0.629,CHAR,2,1)
    s.put(-1.92,1.484,z-0.196,1.134,0.402,0.208,0x3F5347,2,1)
    s.put(-1.92,1.701,z,1.211,0.192,0.634,hue,2,1)
    s.put(-1.92,1.692,z+0.322,1.118,0.114,0.018,BRONZE,2,1)
    for j in range(3):
        var x= -2.28+0.36*Float32(j)
        s.put(x,1.578,z+0.109,0.112,0.091,0.128,BRONZE,2,2)
        s.put(x,1.606,z+0.224,0.038,0.196,0.038,CHAR,2,10,0.356,PI/2)
        s.put(x,1.699,z+0.346,0.071,0.061,0.042,CHAR,2,3)
        latte(s,x,1.282,z+0.149,1,LINEN)
        s.put(x,1.874,z-0.12,0.195,0.167,0.195,0xFFF3D4,40,4)
    # A hand-wheel grinder and stoneware cups stand beside the group heads.
    s.put(-1.029,1.251,z,0.303,0.075,0.401,0x574431,2,1)
    s.put(-1.029,1.41,z-0.062,0.211,0.306,0.237,0x242320,2,2)
    s.put(-1.029,1.647,z-0.062,0.261,0.195,0.261,0x6D4525,2,5)
    s.put(-1.029,1.756,z-0.062,0.284,0.024,0.284,BRONZE,2,2)
    s.put(-1.029,1.516,z+0.079,0.143,0.143,0.055,BRONZE,2,2,0,PI/2)
    s.put(-1.029,1.353,z+0.117,0.097,0.131,0.095,LINEN,40,5)
    # Bakery case with two pastry trays, rolled buns, short loaves and glazing.
    s.put(0.606,1.238,z,2.287,0.05,0.691,WALNUT,1,1)
    for j in range(2):
        var v=1.277+Float32(j)*0.211
        s.put(0.606,v,z,2.21,0.022,0.624,0xCCA471,2,1)
        for k in range(2):
            for i in range(9):
                var x= -0.358+Float32(i)*0.24
                var q=z-0.123+0.251*Float32(k)
                var h=0.094+0.034*rnd(j*47+k*23+i)
                s.put(x,v+h/2+0.01,q,0.193,h,0.144,0xC4722F if i%3 else 0xDE994D,46,3,0.363*rnd(k*27+i))
                if j==1:
                    s.put(x,v+h+0.002,q,0.137,0.047,0.094,0xE8BE89,46,12)
        for k in [-1,1]:
            s.put(0.606+Float32(k)*1.111,v+0.105,z+0.322,0.024,0.214,0.024,BRONZE,2,1)
    s.put(0.606,1.489,z+0.319,2.213,0.42,0.006,0xB0CFCF,27)
    s.put(0.606,1.71,z,2.269,0.029,0.693,BRONZE,2,1)
    s.put(0.606,1.683,z+0.239,2.181,0.022,0.038,0xFFD69C,4)
    warm(s,0.606,1.629,z+0.219,0.283)
    s.sign(2.52,1.368,z+0.154,1.191,0.266,525 if west else 524)
    s.at()


def service(mut s:Set):
    coffeehouse(s,14.5,False)
    coffeehouse(s,-31.24,True)
    # Check-in desk. A ribbed face, brass bell, leather blotter, hotel folios
    # and spun brass lamp fittings sit between the two terminals.
    s.at()
    for i in range(69):
        s.put(-3.122,0.64,22.103+Float32(i)*0.077,0.061,0.859,0.037,0x896044,1,1)
    s.put(-3.087,1.071,24.716,0.023,0.03,5.323,BRONZE,2)
    vessel(s,-3.503,1.17,24.09,1.619,12)
    book(s,-3.421,1.17,24.89,1.456,1.633,0x3B4942,7)
    book(s,-3.424,1.221,24.89,1.339,1.473,0x805033,3)
    s.put(-3.29,1.187,24.491,0.193,0.033,0.193,EBONY,2,2)
    s.put(-3.29,1.213,24.491,0.157,0.111,0.157,BRONZE,2,3)
    s.put(-3.29,1.281,24.491,0.043,0.033,0.043,BRONZE,2,2)
    for i in [-1,1]:
        var z=24.731+Float32(i)*2.086
        s.put(-3.386,1.176,z,0.376,0.012,0.607,0x513328,29,1)
        book(s,-3.415,1.182,z,1.145,PI/2,0x332C22,1)
        votive(s,-3.645,1.17,z+0.139,0.137,BRONZE)
    # The boardroom service is kept low so guests retain a clear sight line.
    s.at(10.25,0,-5.771)
    for i in [-2,-1,0,1,2]:
        var u=Float32(i)*1.861
        s.put(u,0.801,0,0.621,0.018,0.268,0x694833,1,1)
        if i%2==0:
            vessel(s,u,0.81,0,0.589,i+7)
        else:
            urn(s,u,0.81,0,0xF0E4CE)
        votive(s,u-0.18,0.81,0,0.089,BRONZE)
        votive(s,u+0.18,0.81,0,0.067,BRONZE)
    for i in [-1,1]:
        var a=Float32(i)
        s.put(a*6.606,1.474,0,0.094,2.958,7.134,0x9D704B,19)
        for k in range(23):
            s.put(a*6.544,1.472,Float32(k-11)*0.301,0.034,2.942,0.034,0x6A4B39,1,1)
        s.put(a*6.498,2.763,0,0.072,0.053,6.881,0xFFDCAC,4)
    s.at()


def detail_views(mut s:Set):
    s.view(-1.988,1.564,25.514,-3.631,1.314,24.402)
    s.view(12.424,1.732,15.036,13.939,1.46,13.107)
    s.view(18.494,1.496,22.728,20.051,1.283,17.024)
    s.view(15.944,1.574,-3.562,10.162,1.301,-5.948)
