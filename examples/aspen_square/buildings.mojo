"""Building section, open and enclosed circulation, retail, parking and amenities."""
from std.math import sin,cos,abs
from flint.core.math import Vec3
from kit import Set, STEP, PI, PLASTER, WALNUT, CHAR, BRICK, TRIM, LINEN, BRONZE, SNOW, EBONY, INK, OAK, rnd, swatch, BONE
from promenade import garden_shop
from lounge_recipe import FIRE_SPAN, SLATS, oak_strips
from interior import sofa, chair, plant, art, fire, spot, warm, kitchen, table, pendant

def slab(mut s:Set,y:Float32,x:Float32,z:Float32,w:Float32,d:Float32,c:Int,m:Int):
    s.put(x,y-0.098,z,w,0.196,d,c,m)

def core(mut s:Set,f:Int,b:Bool):
    # Same ramp coordinates feed the freestanding walking controller.
    var z=Float32(-10.0 if b else 18.35)
    var a=Float32(1 if b else -1)
    var top=2 if b else 3
    var y=Float32(f)*STEP
    s.at(0,y,z,a)
    if f>=0:
        slab(s,0,-0.96,2.6,4.48,5.2,0xC1AB93,18 if b else 6)
        slab(s,0,3.1,2.6,0.2,5.2,0xC1AB93,18 if b else 6)
        slab(s,0,0,6.365,6.4,2.33,0xC1AB93,18 if b else 6)
        if b:
            slab(s,0,0,-0.234,6.4,0.468,0xABA093,18)
        else:
            slab(s,0,0,-0.29,6.4,0.58,0xC1AB93,6)
    if f<top:
        for j in range(18):
            var t=(Float32(j)+0.5)/18
            s.put(2.14,STEP*t,5.2*t,1.72,STEP/18,5.2/18+0.006,OAK,1)
            s.put(2.14,STEP*(t+0.027),5.2*t-0.135,1.72,0.024,0.058,0xFFDC92,4)
        for i in [-1,1]:
            var u=2.14+Float32(i)*0.828
            s.rod(Vec3(u,0.926,0),Vec3(u,4.126,5.2),0.069,BRONZE)
            for j in range(10):
                var t=Float32(j)/9
                s.put(u,STEP*t+0.46,t*5.2,0.038,0.91,0.038,TRIM,2)
        warm(s,2.1,2.77,2.71,2.4)
    else:
        s.solid(2.14,0.51,0,1.77,1.02,0.1,TRIM,19)
    if f==-1:
        s.solid(2.14,0.51,5.2,1.75,1.02,0.1,TRIM,19)
    for j in [1.28,3.0]:
        s.block(Float32(j),2.6,0.093,5.213)
        if f==top:
            s.put(Float32(j),0.513,2.6,0.072,1.022,5.206,TRIM,19)
    s.solid(-2.007,1.5,1.15,2.277,3,2.18,0x745440,19)
    s.put(-2,1.193,0.033,1.766,2.386,0.119,EBONY,1)
    for j in [-1,1]:
        s.put(-2+Float32(j)*0.4,1.152,-0.062,0.79,2.304,0.097,0x92816B,2,1)
        var u=Float32(j)
        s.put(-2+u*0.845,1.2,-0.129,0.062,2.398,0.082,0xA4845A,2,1)
        s.put(-2+u*0.396,1.143,-0.123,0.766,2.252,0.016,0x796247,29)
        s.put(-2+u*0.398,1.217,-0.136,0.729,0.042,0.019,0xBC9C72,2)
        s.put(-2+u*0.038,1.152,-0.139,0.011,2.286,0.009,0xD4C199,2)
    s.put(-2,2.351,-0.164,1.762,0.1,0.11,BRONZE,2,1)
    s.put(-2,2.294,-0.186,1.617,0.021,0.048,0xFFDEA6,4)
    s.put(-2,0.019,-0.139,1.791,0.038,0.193,TRIM,2)
    s.sign(-2,2.636,-0.127,1.341,0.279,501+f)
    s.put(-0.912,1.247,0.025,0.126,0.34,0.079,BRONZE,2)
    s.put(-0.912,1.29,-0.018,0.051,0.044,0.019,0xFFDD8B,4)
    warm(s,-1.2,2.56,-0.46,1.51)
    if not b and f>0:
        for side in [-1,1]:
            s.solid(Float32(side)*3.151,1.5,3.49,0.092,3,8.12,PLASTER,20)
        s.solid(0,1.5,7.486,6.4,3,0.131,BRICK,10)
        s.solid(0,1.5,-2.844,6.4,3,0.17,PLASTER,20)
        art(s,0,1.64,-2.678,2.947,1.32,4)
        plant(s,-2.327,5.97)
        spot(s,0,5.837)
    if b and f>0:
        s.solid(0,0.506,7.471,6.43,1.012,0.122,CHAR,19)
        for j in [-1,1]:
            s.solid(Float32(j)*3.15,0.503,3.66,0.113,1.006,7.6,CHAR,19)
    s.at()

def shop(mut s:Set,x:Float32,z:Float32,w:Float32,d:Float32,k:Int):
    s.at(x,0,z)
    var r=w*0.5
    s.put(0,2.934,0,w,0.35,0.321,CHAR,19)
    s.sign(0,2.716,0.201,3.125,0.386,510+k)
    for a in [-1,1]:
        var u=Float32(a)
        s.solid(u*(r-0.063),1.5,-d/2,0.125,3,d,0xCDC1AB,20)
        s.solid(u*(r-0.214),1.5,0,0.432,3,0.55,BRICK,10)
        s.put(u*(r/2+0.49),1.32,0,r-1.01,2.64,0.025,0xD4DBDC,27)
        s.block(u*(r/2+0.49),0,r-1.01,0.044)
        for j in range(4):
            s.put(u*(1+(r-1)*Float32(j)/4),1.345,0,0.075,2.69,0.139,TRIM,2)
        s.put(u*r*0.51,0.217,0,r-0.98,0.424,0.17,CHAR,19)
    if k!=4:
        garden_shop(s,w,d,k)
    else:
        s.solid(0,1.5,-d,w,3,0.17,WALNUT,19)
    for i in range(4):
        var u=(Float32(i)-1.5)*w*0.215
        spot(s,u,-1.45);spot(s,u,-d+2.51)
        if k==0 or k==3:
            table(s,u,-3.692,0.976,0.734)
            chair(s,u,-2.86,PI,0xB5784B)
            chair(s,u,-4.502,0,0xB5784B)
            pendant(s,u,-3.72)
        else:
            s.solid(u,0.424,-3.87,1.411,0.848,1.156,0x98785A,1,1)
            for n in range(8):
                s.put(u-0.49+Float32(n%4)*0.33,0.953+Float32(n//4)*0.19,-3.87,0.292,0.166,0.59,swatch(i*42+n),5,7)
    for i in range(3):
        var x=Float32(i-1)*4.64
        spot(s,x,-d*0.56,2.481)
        if k==0 or k==3:
            table(s,x,-d*0.565,1.164,0.756)
            for j in [-1,1]:
                chair(s,x+Float32(j)*0.956,-d*0.565,-Float32(j)*PI/2,0x966343)
        else:
            s.solid(x,0.16,-d*0.569,2.2,0.291,0.722,WALNUT,19)
            for j in range(9):
                var u=x+Float32(j-4)*0.211
                s.put(u,1.17,-d*0.569,0.147,1.731+rnd(j)*0.473,0.059,swatch(i*9+j),1,1,0,0,0.088)
                s.put(u,0.986,-d*0.569+0.057,0.101,0.359,0.107,CHAR,2,1)
            pendant(s,x,-d*0.569,0.375)
    s.solid(0,0.579,-d+2.26,w*0.68,1.158,0.849,OAK,19)
    s.put(0,1.177,-d+2.26,w*0.70,0.072,0.92,LINEN,3,1)
    if k==4:
        for j in range(4):
            s.put(0,0.76+Float32(j)*0.49,-d+0.274,w*0.787,0.062,0.439,EBONY,1)
            for i in range(30):
                s.put((Float32(i)-14.5)*w*0.025,0.946+Float32(j)*0.49,-d+0.23,0.153,0.32,0.153,swatch(i+j*31),0,4 if k==0 else 1)
    for j in [-1,1]:
        var u=Float32(j)
        plant(s,u*(r-0.914),-1.435)
        art(s,u*(r-0.197),1.621,-5.764,2.079,1.03,k+4,-u)
        sofa(s,u*(r-0.741),-5.85,-u*PI/2,0x887664,0xB17A43)
    s.at()

def lounge(mut s:Set):
    for i in [-1,1]:
        var a=Float32(i)
        for j in [-1,1]:
            var z=20+Float32(j)*9.2
            s.solid(a*6.218,1.49,z,0.665,3,0.62,BRICK,10)
            s.block(a*3.813,z,4.416,0.08)
            s.put(a*3.813,1.39,z,4.416,2.78,0.046,0xDBE8EE,27)
            for n in range(4):
                s.put(a*(1.612+Float32(n)*1.445),1.474,z,0.088,2.948,0.137,0x40352D,2)
            s.put(a*3.713,0.12,z,4.6,0.221,0.185,0x4F3D30,1)
        s.solid(a*6.081,1.5,20,0.141,3,18.35,PLASTER,20)
        for j in range(5):
            spot(s,3.512*a,12.11+Float32(j)*3.856,2.26)
        s.put(a*5.834,2.85,20,0.365,0.233,18.006,WALNUT,1)
        s.put(a*5.625,2.903,20,0.041,0.045,17.932,0xFFDA95,4)
    s.put(0,2.869,29.2,12.251,0.28,0.331,CHAR,2)
    s.put(0,2.9,10.8,12.251,0.22,0.331,CHAR,2)
    s.solid(-5.882,1.5,24.663,0.215,3,6.67,WALNUT,19)
    s.sign(-5.749,1.906,24.55,3.124,0.493,505,PI/2)
    s.solid(-3.651,0.549,24.731,1.016,1.098,5.514,0xAF8261,19,1)
    s.put(-3.631,1.114,24.726,1.134,0.111,5.606,LINEN,3,1)
    s.put(-3.117,0.166,24.747,0.037,0.053,5.32,0xFFCC87,4)
    for j in [-1,1]:
        var z=24.731+Float32(j)*1.414
        s.put(-3.551,1.406,z,0.072,0.4,0.688,CHAR,2,1)
        s.put(-3.586,1.271,z,0.216,0.21,0.133,CHAR,2)
        chair(s,-4.783,z,-1.57,0x644F40)
        pendant(s,-3.73,z,0.627)
        warm(s,-2.98,0.326,z,0.656)
    s.put(3.487,0.019,24.618,4.707,0.033,7.108,0xC2AB8F,9)
    s.put(5.796,1.5,24.69,0.38,3,4.698,OAK,19)
    # Fluted white oak and a horizontal firebox, as in the guest lounge.
    s.solid(5.572,1.5,24.69,0.351,3,3.479,0x765037,1)
    var oak=oak_strips()
    var pitch=Float32(3.479)/Float32(SLATS)
    for i in range(SLATS):
        s.put(5.357,1.496,24.69+(Float32(i)+0.5-Float32(SLATS)/2)*pitch,0.09,2.991,pitch*0.69,oak[i],1,1)
    s.put(5.277,0.919,24.691,0.165,0.691,FIRE_SPAN,0x47372D,2,1)
    s.put(5.192,0.923,24.691,0.067,0.594,FIRE_SPAN-0.152,INK,2,1)
    s.put(5.149,0.928,24.691,0.022,0.451,FIRE_SPAN-0.303,INK,7)
    s.put(5.315,0.398,24.69,0.522,0.119,4.562,0x67554B,28,1)
    for i in range(28):
        var e=Float32(i)
        var z=24.69+(e/27-0.5)*(FIRE_SPAN-0.408)
        var h0=0.024+0.048*rnd(i+275)
        s.put(5.105+rnd(i+5)*0.021,0.701+h0*0.38,z,0.066,h0,0.116+0.039*rnd(i),0x312823,3,11,e*0.327,e*0.17)
        s.put(5.127,0.732+h0*0.305,z+0.023,0.057,0.013+0.02*rnd(i+7),0.108,0xFF6820,4,11,0,-0.144)
    for i in range(7):
        var t=Float32(i)
        s.put(5.103,0.731+0.037*rnd(i+7),24.69+(t/6-0.5)*(FIRE_SPAN-0.59),0.056,0.404,0.062,0x35261C,1,10,0.067,1.456+0.34*rnd(i))
    for a in [-1,1]:
        var z=24.69+Float32(a)*2.624
        s.put(5.877,1.479,z,0.193,2.958,1.578,0xAA9888,20)
        art(s,5.738,1.797,z,1.231,1.63,6 if a>0 else 2,-1)
        s.put(5.601,0.661,z,0.454,0.092,1.483,EBONY,1,1)
        s.put(5.531,0.905,z,0.301,0.397,0.301,0xCEB69D,40,20)
        for j in range(6):
            var u=z+Float32(a)*0.283+Float32(j)*0.062
            var h=0.231+0.147*rnd(j+411)
            s.put(5.554,0.707+h/2,u,0.218,h,0.058,swatch(j*11+68),5,1)
            s.put(5.443,0.768,u,0.005,0.011,0.052,BRONZE,2)
        s.put(5.497,0.767,z-Float32(a)*0.34,0.264,0.121,0.264,0x8E724A,41,23)
        for j in range(4):
            var tip=Vec3(5.453+0.178*cos(Float32(j)*2.4),1.31+rnd(87+j)*0.173,z+0.138*sin(Float32(j)*2.4))
            s.rod(Vec3(5.531,1.042,z),tip,0.006,0x536142,1)
            s.put(tip.x,tip.y,tip.z,0.098,0.203,0.084,0x547252,26,26,Float32(j)*2.4,0.578)
        warm(s,5.041,2.506,z,0.749)
        warm(s,4.731,0.819,24.69+Float32(a)*0.671,0.953)
        s.put(3.391,2.839,24.69+Float32(a)*3.192,5.084,0.231,0.389,PLASTER,20)
        s.put(3.39,2.904,24.69+Float32(a)*2.978,5.102,0.052,0.061,0xFFCF8F,4)
        s.put(3.39+Float32(a)*2.361,2.843,24.69,0.387,0.226,6.297,PLASTER,20)
        s.put(3.39+Float32(a)*2.142,2.901,24.69,0.037,0.052,6.002,0xFFD08E,4)
        warm(s,3.39+Float32(a)*1.964,2.781,24.631,1.287)
    # Circular suspension rail over the centre table.
    s.put(3.582,2.634,24.645,1.658,0.27,1.658,0xB28752,2,6)
    s.put(3.582,2.959,24.645,0.512,0.068,0.512,0x8D623E,2,2)
    for j in range(3):
        var t=Float32(j)*PI*2/3
        s.rod(Vec3(3.582+cos(t)*0.75,2.64,24.645+sin(t)*0.75),Vec3(3.582+cos(t)*0.192,2.94,24.645+sin(t)*0.192),0.012,BRONZE)
    # Gallery wall opposite the stair, with a slim picture lamp.
    art(s,5.957,1.844,20.813,2.286,1.106,3,-1)
    s.put(5.883,2.519,20.813,0.192,0.059,1.612,BRONZE,2,1)
    s.put(5.837,2.486,20.813,0.064,0.012,1.408,0xFFE2BB,4)
    warm(s,5.633,2.273,20.813,0.466)
    s.put(5.968,0.133,20.208,0.061,0.266,6.24,0x755B47,1)
    sofa(s,3.453,27.049,PI,0xE1CDB1,0xB87138)
    sofa(s,3.389,22.321,0,0xA8A294,0xA47145)
    table(s,3.663,24.701,1.321,0.41)
    for i in [-1,1]:
        var u=Float32(i)
        var z=24.69+u*0.864
        var spin=u*0.318
        s.block(1.952,z,0.981,0.952)
        s.put(1.952,0.086,z,0.856,0.108,0.856,0x4E3525,1,2)
        s.put(1.952,0.153,z,0.919,0.027,0.919,0xAE8A52,2,2)
        s.put(1.952,0.283,z,0.919,0.274,0.919,0xBFAD98,5,18,spin)
        s.put(1.952,0.542,z,1.084,0.936,1.084,0xCFBFA7,35,17,spin)
        s.put(2.032,0.487,z-u*0.03,0.857,0.222,0.805,0xD9C9B1,35,18,spin)
        s.put(1.786,0.712,z+0.087*u,0.204,0.372,0.551,0x716252 if i>0 else 0x947453,22,8,spin+0.083,0.068*u,-0.37)
    for j in range(7):
        var a=Float32(j)*PI*2/7
        var h=2.161+0.331*rnd(j)
        s.put(3.582+0.719*cos(a),(3+h)/2,24.645+0.719*sin(a),0.013,3-h,0.013,BRONZE,2)
        s.put(3.582+0.719*cos(a),h,24.645+0.719*sin(a),0.209,0.218,0.209,0xFFE0AB,4,3)
    warm(s,3.671,2.01,24.718,2.45)
    for i in [-1,1]:
        plant(s,5.299*Float32(i),28.249,1.216)
        plant(s,5.284*Float32(i),11.784,1.106)
    for j in range(6):
        var z=12.201+Float32(j)*2.991
        spot(s,0,z,1.47)
        if j<2:
            sofa(s,-5.29,z+0.858,PI/2,0x9D8775,0xAD6545)
            art(s,-5.945,1.766,z+0.858,1.583,0.858,j,1)
    s.put(0,2.997,31.195,12.526,0.481,4.433,CHAR,19)
    s.put(0,3.252,31.227,12.618,0.086,4.468,SNOW,11)
    # Cooper canopy. A recessed luminous reveal sits below the folded fascia.
    s.put(0,2.974,33.421,12.568,0.498,0.064,0x29282A,2,1)
    s.put(0,3.187,33.463,12.616,0.039,0.108,0x887558,2,1)
    s.put(0,2.763,33.458,12.581,0.02,0.052,0xAE8962,2)
    s.sign(0,2.976,33.471,5.327,0.391,505)
    s.put(0,2.747,31.331,12.02,0.028,3.894,0xA7673E,1)
    for j in range(18):
        s.put(0,2.725,29.48+0.219*Float32(j),12.031,0.042,0.074,0x8C5D3E,1)
    s.put(0,2.71,32.983,11.46,0.028,0.025,0xF8BD70,4)
    s.put(0,0.009,30.429,3.31,0.037,2.425,0x393633,9,1)
    for i in [-1,1]:
        var u=Float32(i)
        s.solid(u*1.814,1.381,29.244,0.428,2.762,0.657,BRICK,10)
        s.put(u*1.578,1.369,29.533,0.059,2.749,0.15,0x866032,2)
        s.put(u*1.808,1.701,29.654,0.216,0.64,0.148,0x583E25,2,1)
        s.put(u*1.808,1.706,29.752,0.117,0.461,0.095,0xFFCF82,4,1)
        warm(s,u*1.808,1.705,29.954,0.672)
        for j in range(3):
            s.put(u*3.668,0.267,31.84+Float32(j)*0.218,2.632,0.093,0.177,EBONY,1,1)
        s.put(u*2.884,0.317,32.07,0.091,0.495,0.86,CHAR,2,1)
        s.put(u*4.408,0.317,32.07,0.091,0.495,0.86,CHAR,2,1)
    s.put(0,2.571,29.393,3.222,0.236,0.168,0x573721,1)
    s.put(0,2.49,29.471,3.257,0.028,0.084,BRONZE,2)
    for j in [-1,1]:
        s.put(Float32(j)*0.776,1.227,29.43,1.552,2.452,0.022,0xD9E5E3,27,0,0,0,0,Float32(j)*2)
    for i in [-1,1]:
        var x=Float32(i)*3.654
        s.solid(x,0.341,32.07,2.67,0.589,0.77,0x746658,3,1)
        s.put(x,0.652,32.071,2.71,0.089,0.798,0xE9E8EC,11,1)
        for j in range(2):
            s.put(x*Float32(j+1)*0.594,2.702,31.34,0.194,0.046,0.194,0xFFE3B8,4,2)
            warm(s,x*Float32(j+1)*0.594,2.432,31.34,2.914)

def garage(mut s:Set,z:Float32,d:Float32,b:Bool):
    s.at(0,-STEP,z)
    slab(s,0,0,0,79.6,d,0x898889,18)
    for a in [-1,1]:
        var t=Float32(a)
        s.solid(t*39.72,1.5,0,0.16,3,d,0x928F88,3)
        s.solid(0,1.5,t*(d*0.5-0.076),79.56,3,0.15,0x97948A,3)
        for i in range(12):
            var u=Float32(i)*6.2-34.1
            s.put(u,2.736,t*2.59,2.412,0.093,0.151,LINEN,4)
            s.light(u,2.413,t*2.59,1.32,1.401,1.52)
            if abs(u)>9:
                s.solid(u,1.5,t*3.86,0.54,3,0.54,0xAAA9A4,3)
                s.put(u,1.049,t*3.86,0.57,0.212,0.57,0xED9B34,0)
                for j in range(2):
                    s.put(u+3.1*Float32(j),0.01,t*6.103,0.098,0.016,4.81,LINEN,0)
                if i%3!=0:
                    s.solid(u+1.64,0.604,t*6.39,1.904,0.838,4.374,swatch(i+9),2,7)
                    s.put(u+1.64,1.181,t*6.42,1.761,0.689,2.81,0x283440,2,7)
                    s.put(u+1.64,1.512,t*6.55,1.631,0.116,2.22,swatch(i+9),2,7)
                    for k in [-1,1]:
                        for m in [-1,1]:
                            s.put(u+1.64+Float32(k)*0.874,0.351,t*6.39+Float32(m)*1.31,0.665,0.235,0.665,INK,0,2,0,0,PI/2)
                        s.put(u+1.64+Float32(k)*0.608,0.745,t*4.208,0.38,0.16,0.021,0xAF3029,0,1)
    if b:
        for i in range(3):
            var x=18.131+Float32(i)*2.275
            spot(s,x,-2.17,2.54)
        for j in range(3):
            var u=20.825+Float32(j)*1.488
            s.block(u,-2.942,0.845,1.82)
            for k in [-1,1]:
                s.put(u,0.41,-2.942+Float32(k)*0.611,0.719,0.125,0.719,TRIM,2,2,0,0,PI/2)
                s.put(u,0.066,-2.942+Float32(k)*0.611,0.739,0.121,0.156,CHAR,2,1)
            s.rod(Vec3(u,0.36,-2.33),Vec3(u,1.194,-3.619),0.109,OAK)
            s.rod(Vec3(u,0.371,-3.54),Vec3(u,1.018,-2.448),0.087,CHAR)
            s.put(u,1.049,-2.448,0.255,0.118,0.389,INK,5,7)
            s.put(u,1.231,-3.619,0.664,0.074,0.074,INK,2,1)
        s.solid(11.706,1.5,5.797,0.18,3,9.965,TRIM,20)
        s.solid(22.076,1.5,0.8,20.619,3,0.15,PLASTER,20)
        s.sign(11.598,1.937,3.057,2.282,0.414,516,-PI/2)
        s.put(20.885,0.019,-2.621,16.672,0.036,6.476,0x504C47,9)
        for k in range(6):
            var station=13.862+Float32(k)*2.671
            s.put(station,1.532,0.688,2.626,2.921,0.041,0x846443,19)
            art(s,station,1.656,0.619,1.899,1.194,3+k%3,2)
            s.put(station,2.917,-0.973,1.861,0.077,0.098,0xF7F0DB,4,1)
            s.light(station,2.601,-0.973,2.493,2.316,1.996)
        for k in range(3):
            var h=0.322+Float32(k)*0.319
            s.solid(24.721,h,0.364,2.589,0.076,0.411,CHAR,2,1)
            for i in range(6):
                var u=23.682+Float32(i)*0.407
                s.put(u,h+0.147,0.337,0.041,0.252,0.041,0xAFA799,41,10,0,0,PI/2)
                for a in [-1,1]:
                    s.put(u+Float32(a)*0.118,h+0.147,0.337,0.18,0.111,0.18,0x252725,2,10,0,0,PI/2)
        for a in [-1,1]:
            s.put(24.721+Float32(a)*1.201,0.552,0.37,0.082,1.106,0.293,TRIM,2,1)
        for j in range(4):
            var u=13.77+Float32(j)*1.856
            s.solid(u,0.184,-2.71,1.101,0.34,2.43,CHAR,2,1)
            s.put(u,0.37,-2.693,0.808,0.032,2.11,INK,0)
            for k in [-1,1]:
                s.put(u+Float32(k)*0.511,0.849,-3.598,0.066,1.41,0.072,TRIM,2,0,0,-0.156)
            s.put(u,1.486,-3.661,1.204,0.511,0.174,CHAR,2,1,0,-0.288)
            s.put(u,1.491,-3.563,0.697,0.332,0.027,0x558899,8,0,0,-0.288,0,Float32(4+j))
            for k in [-1,1]:
                var x=u+Float32(k)*0.508
                s.put(x,1.149,-3.232,0.066,0.633,0.066,INK,2,2,0,PI/2)
                s.put(x,0.348,-2.602,0.067,0.051,1.936,0x878A89,41,1)
                s.put(u+Float32(k)*0.412,1.433,-3.537,0.102,0.039,0.056,0xAB3732 if k==1 else 0x428B59,0,1)
            s.put(u,1.173,-3.373,0.969,0.053,0.072,INK,2,1)
        s.put(17.209,1.528,-5.719,8.579,2.308,0.091,0xACB3B5,21)
        s.solid(17.209,1.5,-5.837,10.807,3,0.121,TRIM,20)
        s.sign(16.245,2.048,0.899,2.379,0.413,516)
    s.at()

def meeting(mut s:Set):
    s.at(10.25,0,-5.771)
    slab(s,0,0,0,13.6,7.415,0x918074,9)
    slab(s,STEP,0,0,13.6,7.415,0x555B5A,19)
    s.put(0,STEP+0.032,0,13.605,0.066,7.41,SNOW,11)
    for j in [-1,1]:
        s.solid(6.738*Float32(j),1.5,0,0.12,3,7.414,PLASTER,20)
        s.block(3.877*Float32(j),3.609,5.784,0.098)
        s.put(3.877*Float32(j),1.36,3.609,5.784,2.72,0.037,LINEN,27)
    s.solid(0,1.5,-3.637,13.57,3,0.123,PLASTER,20)
    s.put(0,2.82,3.613,13.59,0.36,0.24,CHAR,2)
    s.sign(0,2.791,3.76,2.569,0.311,517)
    for i in range(11):
        if i!=5: s.put((Float32(i)-5)*1.31,1.37,3.603,0.079,2.74,0.116,CHAR,2)
        if i!=5:
            var u=(Float32(i)-5)*0.937
            for j in [-1,1]:
                chair(s,u,1.238*Float32(j),PI if j>0 else 0,0x967A56)
                var a=Float32(j)
                s.put(u,0.804,a*0.534,0.238,0.022,0.313,0x324347,1,1,a*0.074)
                s.put(u,0.819,a*0.534,0.216,0.008,0.282,LINEN,0,1,a*0.074)
                s.put(u+0.153,0.806,a*0.529,0.012,0.013,0.176,BRONZE,2,1,-0.093*a)
                s.put(u-0.16,0.866,a*0.283,0.087,0.147,0.086,0x5F777A,2,5)
                s.put(u-0.16,0.938,a*0.283,0.068,0.007,0.068,0x445457,2,2)
    s.solid(0,0.734,0,10.19,0.116,1.621,0x49362E,1,1)
    for i in range(5):
        var u=Float32(i-2)*2.056
        s.put(u,0.35,0,0.231,0.7,1.13,TRIM,2)
        pendant(s,u,0,0.851)
    art(s,0,1.676,-3.511,3.179,1.583,1)
    for j in [-1,1]:
        var side=Float32(j)
        s.put(side*4.201,1.477,-3.551,4.949,2.953,0.084,0x8D674D,19)
        s.put(side*4.19,2.781,-3.49,4.871,0.061,0.053,0xFFC78A,4)
        art(s,side*4.067,1.558,-3.404,2.091,1.258,5+j)
        warm(s,side*4.204,2.492,-2.841,1.982)
        s.put(side*6.523,1.757,0,0.134,1.712,2.943,0x40352C,1,1)
        art(s,side*6.412,1.757,0,2.744,1.524,7,-side)
    s.at()

def _durant_end(mut s:Set,side:Float32):
    # Continue the masonry wall to the underside of 126's projecting third
    # floor. The stanchions and diagonal knee braces finish above the walk.
    var z=Float32(-19.667)
    var x=38.108*side
    var east=side>0
    var stories=2 if east else 3
    var h=STEP*Float32(stories)
    var trim=0x3D3732 if east else 0x313937
    var stone=0x9C856B if east else 0x927863
    s.put(x+0.062*side,0.296,z,0.147,0.612,13.517,stone,3)
    s.put(x+0.082*side,0.617,z,0.203,0.086,13.532,0xB0997F,28)
    for n in [-1,1]:
        var v=z+Float32(n)*6.348
        s.put(x+side*0.086,h/2,v,0.19,h,0.759,BRICK,10)
        s.put(x+side*0.189,2.283,v,0.184,0.543,0.218,CHAR,2)
        s.put(x+side*0.277,2.282,v,0.094,0.381,0.133,0xFFCA88,4)
    for floor in range(3):
        # A timber sun screen terminates each gallery. It is supported on
        # the outer guard, never on the walking side of the floor plate.
        var y0=STEP*Float32(floor)
        var edge=38.051*side
        s.put(edge,y0+1.066,-11.72,0.163,0.106,2.586,0x6A4C34,1)
        s.put(edge,y0+0.116,-11.72,0.143,0.184,2.569,stone,3)
        s.put(edge,y0+3.014,-11.72,0.197,0.144,2.541,trim,1)
        for j in range(6):
            var v=-12.721+Float32(j)*0.406
            var angle=Float32(0.472 if (floor+Int(side))%2==0 else -0.571)
            s.put(edge,y0+2.014,v,0.155,1.937,0.064,0x7A5236,1,0,angle)
        var cantilever=east and floor==2
        var u=Float32(42.061) if cantilever else x
        var y=STEP*Float32(floor)
        var count=3 if cantilever or (not east and floor==0) else 4
        var step=11.826/Float32(count)
        var width=step*(0.592+0.049*rnd(floor*617+Int(side)))
        s.put(u+side*0.051,y+3.095,z,0.151,0.186,13.571,trim,1)
        for k in range(count):
            var v=z+step*((Float32(k)+0.5)-Float32(count)/2)
            var mid=y+1.692
            var lit=0xC69462 if (floor+k)%3==1 else 0x3F4953
            # Separate stone reveals, pressed-steel caps and muntins.
            s.put(u+side*0.065,mid,v,0.167,1.86,width+0.212,trim,1)
            s.put(u+side*0.156,mid,v,width,1.699,0.028,lit,16,0,PI/2)
            s.put(u+side*0.188,mid,v,0.069,1.763,0.046,trim,2)
            s.put(u+side*0.186,mid+0.307,v,0.074,0.056,width,trim,2)
            s.put(u+side*0.117,mid-0.972,v,0.321,0.137,width+0.496,stone,28)
            s.put(u+side*0.177,mid+0.99,v,0.369,0.144,width+0.419,0xAD967A,3)
            s.put(u+side*0.139,mid+1.086,v,0.498,0.063,width+0.453,trim,2)
            if not east or cantilever:
                s.put(u+side*0.175,mid-0.877,v,0.239,0.066,width+0.451,SNOW,11)
                for n in [-1,1]:
                    s.put(u+side*0.074,mid,v+Float32(n)*(width/2+0.24),0.164,1.799,0.234,0x485044 if cantilever else 0x6F4B3B,19)
    if east:
        s.put(40.056,6.199,z,4.074,0.154,13.454,0x876447,1)
        s.put(41.938,6.194,z,0.327,0.363,13.627,trim,2)
        for i in range(5):
            var v=z+(Float32(i)-2)*3.164
            s.put(40.003,6.05,v,4.148,0.253,0.207,0x5E4634,1)
            s.put(38.197,5.368,v,0.245,1.574,0.234,trim,1)
            s.put(39.601,5.353,v,2.877,0.191,0.182,0x74523A,1,0,0,0,0.44)
            s.put(38.191,4.627,v,0.357,0.284,0.311,0x39312D,2)
            s.put(40.909,5.918,v,0.279,0.052,0.152,0xEFC78B,4)
        # Finish the blank plaster band above the east gallery return.
        s.put(39.999,7.989,-12.922,3.983,3.091,0.153,0x654D39,19)
        s.put(39.997,6.503,-12.835,4.041,0.198,0.187,trim,1)
        for j in range(3):
            var u=38.849+Float32(j)*1.138
            s.put(u,8.066,-12.791,1.108,1.928,0.197,trim,1)
            s.put(u,8.06,-12.682,0.967,1.763,0.032,0x9A714E if j==0 else 0x434548,16)
        s.put(39.979,7.038,-12.728,3.691,0.127,0.364,stone,28)
        s.put(39.979,9.074,-12.614,3.654,0.152,0.554,trim,1)


def property_shell(mut s:Set):
    for f in range(-1,4):
        core(s,f,False)
        if f<3:
            core(s,f,True)
        if f<0:
            continue
        var y=Float32(f)*STEP
        if f>0:
            slab(s,y,0,20,79.6,2.2,0xAB9E8D,9)
            slab(s,y,0,25.15,6.401,8.1,0xA88666,6)
            s.put(0,y+3.01,20,79.6,0.059,2.206,0xE8E2D5,20)
            for a in [-1,1]:
                s.put(0,y+2.903,20+Float32(a)*0.972,79.6,0.074,0.096,0xDBD2C6,1)
            s.at(0,y,20)
            for j in range(25):
                spot(s,Float32(j-12)*3.068,0,1.132)
            for j in [-1,1]:
                s.solid(Float32(j)*39.731,1.5,0,0.131,3,2.156,OAK,19)
                s.put(Float32(j)*39.63,1.55,0,0.094,3,2.109,0xDBCAAC,20)
                s.put(Float32(j)*39.574,1.09,0,0.096,2.18,1.341,0x997045,1)
                s.put(Float32(j)*39.49,1.386,0,0.082,0.088,0.761,BRONZE,2)
                warm(s,Float32(j)*38.61,2.481,0,1.551)
            s.at()
        else:
            for j in [-1,1]:
                slab(s,0,Float32(j)*21.5,20,36.6,18.4,0xA47B56,6)
                for k in range(2):
                    shop(s,Float32(j)*(14.5+Float32(k)*16.74),29.2,16.74,18.4,k+(2 if j<0 else 0))
            slab(s,0,0,24.45,6.4,9.5,0xC8AB87,6)
            lounge(s)
            s.put(0,3.014,23.817,79.6,0.064,10.93,0xE4D8C6,20)
            for k in [-1,1]:
                s.put(Float32(k)*21.512,3.014,14.57,36.563,0.064,7.534,LINEN,20)
        if f<3:
            slab(s,y,0,-11.72,76,2.56,0xB4A18D,18)
            s.at(0,y,-11.72)
            for k in [-1,1]:
                s.solid(Float32(k)*37.94,0.528,0,0.115,1.056,2.592,CHAR,19)
                if f>0:
                    s.solid(Float32(k)*16.797,0.517,1.21,27.162,1.034,0.114,CHAR,19)
                    s.put(Float32(k)*16.797,1.061,1.21,27.2,0.061,0.144,SNOW,11)
                    s.put(Float32(k)*16.797,0.051,1.274,27.19,0.137,0.132,0x725344,1)
                    s.put(Float32(k)*16.797,0.906,1.297,27.19,0.169,0.113,0x6F5541,1)
                    for bay in range(8):
                        var ex=Float32(k)*(3.359+3.817*Float32(bay))
                        s.put(ex,1.51,1.293,0.185,3.105,0.208,0x5A493B,1,1)
                        s.put(ex,0.605,1.387,0.244,1.213,0.191,0x65473D,10)
                        s.put(ex,1.227,1.392,0.282,0.063,0.219,SNOW,11,1)
                        s.put(ex,2.451,1.403,0.126,0.363,0.138,CHAR,2,1)
                        s.put(ex,2.451,1.478,0.079,0.27,0.04,0xFFCE85,4)
                        s.put(ex,2.917,1.219,0.26,0.203,0.907,CHAR,2,1)
                        for bar in range(4):
                            s.put(ex+Float32(k*bar)*0.932,0.506,1.286,0.057,0.973,0.058,0x826755,1)
                if f==2 and k==1:
                    s.solid(34.192,0.523,1.21,7.7,1.046,0.121,TRIM,19)
            for j in range(20):
                spot(s,Float32(j)*3.8-36.1,0.106,1.075)
            s.at()
    for j in [-1,1]:
        var a=Float32(j)
        for k in range(7):
            var u=Float32(k)*12.2-36.6
            for z in [10.8,29.2]:
                if k>0 and k<6 and j==1:
                    var x=u+Float32(3.2 if k>3 else -3.2)
                    if k!=3:
                        s.put(x,8,Float32(z),0.735,9.78,0.756,BRICK,10)
                        var side=Float32(-1 if z<20 else 1)
                        s.put(x,8.123,Float32(z)+side*0.45,1.298,9.91,0.282,BRICK,10)
                        s.put(x,13.09,Float32(z)+side*0.431,1.381,0.117,0.722,CHAR,2)
                        s.put(x,13.18,Float32(z)+side*0.431,1.409,0.087,0.756,SNOW,11)
        s.put(0,8.017,20+a*9.265,6.262,9.711,0.374,BRICK,10)
        for k in [-1,1]:
            s.put(Float32(k)*1.851,8.052,20+a*9.472,0.327,9.741,0.12,CHAR,2)
        s.put(a*39.902,6.416,20,0.285,12.87,18.425,BRICK,10)
        var height=Float32(6.4 if j>0 else 9.6)
        _durant_end(s,a)
        s.put(a*38.025,height/2,-19.667,0.167,height,13.53,BRICK,10)
        if j>0:
            s.put(41.967,8.0,-19.667,0.167,3.2,13.53,BRICK,10)
            s.put(40.0,6.328,-19.66,4.08,0.138,13.538,0x68574B,1)
    # The upper return of the Durant gallery projects over the courtyard walk.
    # Continue the structural grid to the ground and finish its exposed end.
    for k in range(3):
        var z=Float32(k)*3.617-9.959
        for edge in [-37.783,-30.637]:
            var u=Float32(edge)
            s.solid(u,1.57,z,0.473,3.143,0.549,BRICK,10,1)
            s.put(u,0.272,z,0.564,0.553,0.644,0x716656,3,1)
            s.put(u,2.911,z,0.557,0.308,0.621,0x493B33,1,1)
        s.put(-30.359,6.447,z,0.222,6.314,0.427,BRICK,10)
    for floor in range(2):
        var y=4.716+3.2*Float32(floor)
        s.put(-30.359,y,-6.39,0.147,3.146,7.986,0x6B5546,19)
        s.put(-30.184,y+1.424,-6.39,0.302,0.232,8.113,CHAR,2,1)
        s.put(-30.221,y-1.451,-6.39,0.217,0.125,8.158,0x5E4939,1,1)
        for j in range(2):
            var z=Float32(j)*3.617-8.152
            s.put(-30.223,y+0.082,z,0.175,1.699,2.63,0x2B2722,2,1)
            s.put(-30.122,y+0.082,z,0.041,1.524,2.437,0x56616A,21)
            s.put(-30.066,y-0.798,z,0.266,0.113,2.772,0x76685A,28,1)
            for i in [-1,1]:
                s.put(-30.087,y+0.082,z+Float32(i)*0.424,0.079,1.576,0.065,0x383735,2)
    for k in range(6):
        var h=Float32(6.412 if k==5 else 9.712)
        s.put(Float32(k)*15.2-38,h/2,-26.408,0.498,h,0.59,BRICK,10)
    for j in range(2):
        var z=Float32(20.0 if j==0 else -18.4)
        var h=Float32(12.8 if j==0 else 9.6)
        var w=Float32(80.5 if j==0 else 77.12)
        var d=Float32(20.74 if j==0 else 18.241)
        s.put(0,h-0.028,z,w,0.446,d,CHAR,19)
        s.put(0,h+0.241,z,w+0.145,0.134,d+0.136,SNOW,11)
        for a in [-1,1]:
            var t=Float32(a)
            s.put(0,h-0.179,z+t*(d/2+0.043),w+0.116,0.091,0.139,0x171C21,2)
            s.put(0,h+0.119,z+t*(d/2+0.034),w+0.189,0.052,0.126,0x777D80,2)
            for k in range(6):
                var u=Float32(k)*12.2-30.5
                s.put(u,h+0.495,z+t*2.039,0.869,0.51,1.193,0x4E4E4D,2,1)
                s.put(u,h+0.809,z+t*2.039,0.937,0.155,1.283,SNOW,11,7)
    s.put(39.773,9.592,-19.69,4.35,0.335,14.38,CHAR,19)
    s.put(39.773,9.79,-19.69,4.36,0.102,14.4,SNOW,11)
    for j in [-1,1]:
        s.put(Float32(j)*34.2,Float32(6.41 if j==1 else 9.61),-6.36,7.808,0.207,8.601,CHAR,19)
    shop(s,-30.4,-13,15.2,13.4,4)
    slab(s,0,-30.4,-19.7,15.2,13.4,0xBD9767,6)
    garage(s,20,18.4,False)
    garage(s,-15.5,23,True)
    meeting(s)
