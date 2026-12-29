"""Listening equipment, plants, soft furnishings and the galley."""
from stage import Set, PI, OAK, EBONY, INK, BRONZE, BONE, PAPER, JADE, RUST, rnd, swatch
from rain_layout import Layout
from flint.core.math import Vec3
from std.math import sin, cos


def fern(mut s: Set, x: Float32,y: Float32,z: Float32,h: Float32):
    s.put(x,y+0.136*h,z,0.33*h,0.272*h,0.33*h,0x86523A,12,5)
    s.put(x,y+0.266*h,z,0.348*h,0.048*h,0.348*h,0xBE8251,12,2)
    s.put(x,y+0.291*h,z,0.323*h,0.012*h,0.323*h,0x292016,0,2)
    # Stalks and leaves sample the same bend field relative to the soil.
    var root=y+0.24*h
    for i in range(36):
        var a=Float32(i)*2.399
        var b=0.25+0.71*rnd(5*i)
        var radius=(0.10+0.26*(1-b))*h
        var p=Vec3(x+radius*sin(a),y+(0.23+0.63*b)*h,z+radius*cos(a))
        s.rod(Vec3(x,root,z),p,0.006*h,0x586339,38,root)
        var th=1.82-b*1.3
        var length=(0.26+0.21*rnd(i))*h
        var cen=p+Vec3(sin(th)*sin(a),cos(th),sin(th)*cos(a))*length*0.37
        s.put(cen.x,cen.y,cen.z,length*0.31,length,0.022*h,0x476330 if i%3 else 0x79823F,17,11,a,th,rnd(i+68)-0.5,root)


def cup(mut s: Set,x: Float32,y: Float32,z: Float32,col: Int):
    s.put(x,y+0.009,z,0.18,0.017,0.18,col,12,5)
    s.put(x,y+0.064,z,0.107,0.105,0.107,col,12,5)
    s.put(x,y+0.116,z,0.098,0.002,0.098,0x29170E,14,2)
    s.put(x+0.056,y+0.076,z,0.064,0.08,0.064,col,12,12,0,PI/2)


def bottle(mut s: Set,x: Float32,y: Float32,z: Float32,h: Float32,col: Int):
    s.put(x,y+h*0.32,z,0.29*h,0.64*h,0.29*h,col,18,2)
    s.put(x,y+h*0.64,z,0.29*h,0.23*h,0.29*h,col,18,3)
    s.put(x,y+h*0.83,z,0.11*h,0.33*h,0.11*h,col,18,2)
    s.put(x,y+h*0.96,z,0.125*h,0.08*h,0.125*h,BRONZE,2,2)
    s.put(x,y+0.316*h,z,0.296*h,0.315*h,0.296*h,BONE,19,2)


def lantern(mut s: Set,x: Float32,y: Float32,z: Float32,w: Float32,h: Float32,base: Float32):
    if base<0:
        s.put(x,(3.16+y)/2,z,0.013,3.16-y,0.013,INK,2,10)
        s.put(x,3.085,z,0.16,0.12,0.16,INK,2,2)
    else:
        s.put(x,(y+base)/2,z,0.027,y-base,0.027,BRONZE,2,2)
        s.put(x,base+0.034,z,w*0.69,0.057,w*0.69,EBONY,2,2)
    s.put(x,y,z,w,h,w,0xFFCD81,5,3)
    for i in range(1,18):
        var a=Float32(i)*PI/18
        var r=w*sin(a)
        s.put(x,y+cos(a)*h*0.499,z,r*1.012,0.077,r*1.012,0xA06533,2,6)
    for i in [-1,1]:
        s.put(x,y+h*0.49*Float32(i),z,w*0.212,0.035,w*0.212,EBONY,2,2)


def lounge(mut s: Set):
    # Woven pile and loose knotted fringe.
    s.put(-1.79,0.016,-0.78,3.13,0.029,3.72,0x9C492C,6)
    for i in range(93):
        var x=-3.33+Float32(i)*0.0334
        for j in [-1,1]:
            s.put(x,0.013,-0.78+Float32(j)*1.87,0.016,0.014,0.09+0.05*rnd(i),0xBC986D,3,0,0.36*rnd(i))
    for i in [-1,1]:
        for j in [-1,1]:
            s.put(-3.67+0.412*Float32(i),0.112,-0.78+Float32(j)*1.378,0.092,0.21,0.092,EBONY,1,5)
    s.put(-3.67,0.231,-0.78,1.101,0.17,3.13,0x6D361C,1,1)
    s.put(-4.075,0.611,-0.78,0.249,0.761,3.08,0x894225,3,7,0,0,-0.1)
    for j in range(3):
        var z=-1.711+Float32(j)*0.93
        s.put(-3.576,0.425,z,0.97,0.277,0.932,0xB3582B,3,7)
        s.put(-3.908,0.771,z,0.279,0.684,0.91,0xB45A33,3,7,0,0,0.20)
        for k in range(3):
            s.put(-3.783,0.742,z+Float32(k-1)*0.253,0.032,0.032,0.032,0x743C27,3,11)
    for i in [-1,1]:
        var z=-0.78+Float32(i)*1.468
        s.put(-3.681,0.533,z,1.111,0.596,0.231,0x9F4C2A,3,7)
        s.put(-3.57,0.785,z-Float32(i)*0.32,0.256,0.519,0.55,JADE if i==1 else 0xCE974B,21,8,Float32(i)*0.22,-0.2,0.38)
    s.put(-3.409,0.717,-1.48,0.253,0.377,0.55,0xBBA27C,21,8,-0.27,0.20,0.41)
    # Coffee table, LP covers, tea, ceramic tray and single-stem arrangement.
    for i in [-1,1]:
        s.put(-1.66,0.204,-0.76+Float32(i)*0.587,0.71,0.35,0.075,0x3B2920,1,1)
    s.put(-1.66,0.409,-0.76,0.96,0.079,1.64,0x955F34,1,1)
    for i in range(4):
        s.put(-1.574,0.46+Float32(i)*0.025,-0.287,0.366,0.024,0.362,swatch(i),11,0,Float32(i)*0.092)
    cup(s,-1.883,0.449,-0.691,0xF5ECD2)
    cup(s,-1.414,0.449,-0.90,JADE)
    s.put(-1.76,0.475,-1.23,0.346,0.052,0.346,INK,1,2)
    s.put(-1.76,0.588,-1.23,0.146,0.203,0.146,0x395853,12,3)
    s.put(-1.76,0.69,-1.23,0.066,0.076,0.066,0x496F65,12,2)
    for i in range(7):
        var a=Float32(i)*2.398
        var p=Vec3(-1.76+sin(a)*0.134,0.832+0.19*rnd(i),-1.23+cos(a)*0.147)
        s.rod(Vec3(-1.76,0.7,-1.23),p,0.005,0x43472B,0)
        for k in range(5):
            var u=Float32(k)*1.2566
            s.put(p.x+0.018*cos(u),p.y,p.z+0.015*sin(u),0.032,0.045,0.03,0xD65C29,3,11,u,0.89)
    lantern(s,-3.94,1.584,1.032,0.57,0.652,0)
    lantern(s,-2.43,2.393,-1.597,0.711,0.543,-1)
    fern(s,-3.72,0,-2.905,1.92)
    fern(s,-3.98,0.93,2.622,0.878)
    fern(s,-0.002,0.547,-3.4,0.521)
    for k in range(5):
        bottle(s,-4.067+0.093*sin(Float32(k)*2),0.932,1.675+Float32(k)*0.114,0.229+0.125*rnd(k),JADE if k%2 else 0x6B401F)


def stereo(mut s: Set,l: Layout):
    var x=l.rack
    s.put(x+0.278,0.445,-1.637,0.651,0.734,2.987,0x6C4126,1,1)
    s.put(x+0.28,0.824,-1.637,0.709,0.067,3.049,OAK,1,1)
    for i in range(62):
        var z=-3.063+Float32(i)*0.0465
        s.put(x-0.066,0.448,z,0.053,0.633,0.024,0xAB7145,1,1)
    for k in range(2):
        var z=-2.744+Float32(k)*2.176
        s.put(x+0.206,1.32,z,0.508,0.921,0.55,OAK,31,1,0,0,0,Float32(k))
        s.put(x-0.047,1.32,z,0.039,0.882,0.511,0x302823,13)
        for j in range(2):
            var y=1.17+0.403*Float32(j)
            var d=0.407-0.205*Float32(j)
            s.put(x-0.088,y,z,d,0.043,d,INK,2,2,0,0,PI/2)
            s.put(x-0.114,y,z,d*0.898,0.037,d*0.898,0xC4995A if j==0 else EBONY,28 if j==0 else 13,5,0,0,-PI/2)
            s.put(x-0.142,y,z,d*0.316,0.058,d*0.316,INK,2,3,0,0,PI/2)
            s.put(x-0.111,y,z,d*0.976,0.42,d*0.976,0x78583C,2,6,0,0,PI/2)
        s.put(x-0.083,0.931,z,0.008,0.028,0.106,BRONZE,2)
    # Tags 31–33 identify the cabinets, receiver and deck for spatial audio and picking.
    s.put(x+0.26,0.995,-2.044,0.512,0.26,0.704,0xBBAC91,32,1)
    s.put(x-0.005,1.044,-2.067,0.021,0.085,0.551,0x243834,14)
    for j in range(36):
        s.put(x-0.017,1.049,-2.306+Float32(j)*0.013,0.004,Float32(0.017 if j%4 else 0.041),0.004,0xFFB546,27,0,0,0,0,Float32(j)/35)
    for j in range(7):
        var d: Float32=0.089 if j%6==0 else 0.043
        s.put(x-0.015,0.944,-2.337+Float32(j)*0.097,d,0.055,d,0xD9D2BC,2,2,0,0,PI/2)
    # Record player, platter, label, stylus and tonearm.
    s.put(x+0.228,0.929,-1.269,0.557,0.141,0.66,EBONY,33,1)
    s.put(x+0.223,1.014,-1.326,0.474,0.042,0.474,0xCBC0AA,2,2)
    s.put(x+0.223,1.038,-1.326,0.459,0.013,0.459,INK,25,2)
    s.put(x+0.223,1.046,-1.326,0.149,0.005,0.149,RUST,26,2)
    s.put(x+0.223,1.056,-1.326,0.012,0.028,0.012,BRONZE,2,2)
    s.put(x+0.405,1.043,-1.006,0.081,0.085,0.081,INK,2,2)
    s.rod(Vec3(x+0.405,1.086,-1.006),Vec3(x+0.114,1.073,-1.157),0.017,0xDED5C6)
    s.put(x+0.098,1.064,-1.171,0.06,0.032,0.03,RUST,2,0,-0.52)
    # LP ledges and jacket art.
    for k in range(2):
        var y=1.526+0.683*Float32(k)
        s.put(1.608,y,-1.662,0.243,0.046,1.604,OAK,1,1)
        s.put(1.512,y-0.033,-1.662,0.02,0.012,1.533,0xFFB157,4)
        for j in range(3):
            s.put(1.653,y+0.272,-2.17+0.502*Float32(j),0.056,0.478,0.47,swatch(k*3+j),29,0,0,0,-0.09,Float32(j+k*3))
    fern(s,1.31,1.782,-2.75,0.667)


def galley(mut s: Set):
    s.put(2.26,0.443,3.32,4.34,0.886,0.66,EBONY,1)
    s.put(2.26,0.906,3.32,4.36,0.067,0.719,0xD4C3A1,15,1)
    s.put(2.26,1.456,3.601,4.34,1.09,0.075,0x54867D,15)
    for k in range(7):
        var x=0.413+Float32(k)*0.614
        s.put(x,0.471,2.984,0.591,0.792,0.037,0x96613B,1,1)
        s.put(x,0.782,2.942,0.249,0.018,0.041,BRONZE,2,1)
        s.put(x,2.419,3.404,0.597,0.873,0.458,OAK,1,1)
        s.put(x-0.239,2.164,3.15,0.022,0.215,0.045,BRONZE,2,1)
    s.put(2.26,1.955,3.362,4.323,0.099,0.508,EBONY,1)
    s.put(2.26,1.892,3.226,4.26,0.025,0.046,PAPER,4)
    s.put(1.536,0.944,3.299,0.931,0.02,0.461,0x685F50,2,1)
    s.put(1.536,0.957,3.299,0.839,0.019,0.396,0x322C24,2,1)
    s.put(1.547,1.166,3.519,0.039,0.436,0.039,BRONZE,2,2)
    s.put(1.547,1.365,3.396,0.038,0.258,0.038,BRONZE,2,2,0,PI/2)
    s.put(1.547,1.326,3.285,0.043,0.096,0.043,BRONZE,2,2)
    for j in range(4):
        bottle(s,0.268+Float32(j)*0.143,0.942,3.29,0.255+rnd(88+j)*0.168,JADE if j%2 else EBONY)
    fern(s,2.418,0.94,3.343,0.684)
    s.put(3.406,0.962,3.261,0.973,0.044,0.495,INK,2,1)
    for j in range(2):
        var x=3.174+Float32(j)*0.452
        s.put(x,1,3.268,0.335,0.032,0.335,0x463E35,2,2)
        s.put(x,1.115,3.268,0.244,0.177,0.244,0x915034,2,2)
        s.put(x,1.201,3.268,0.256,0.053,0.256,0xAB7849,2,3)
        s.put(x,1.24,3.268,0.056,0.054,0.056,INK,2,3)
        s.put(x,1.162,3.099,0.043,0.036,0.184,EBONY,1,1)
    s.put(2.36,0.454,1.47,2.291,0.91,0.58,0x603823,1,1)
    s.put(2.36,0.964,1.47,2.55,0.10,0.71,0xB8A789,15,1)
    for i in range(31):
        s.put(1.282+Float32(i)*0.072,0.498,1.154,0.042,0.82,0.065,OAK,1)
    for k in range(2):
        var x=1.73+1.18*Float32(k)
        s.put(x,0.687,0.92,0.436,0.092,0.436,0x854225,3,2)
        s.put(x,0.229,0.92,0.353,0.192,0.353,BRONZE,2,6)
        for j in range(4):
            var a=Float32(j)*PI/2
            s.rod(Vec3(x+0.19*sin(a),0,0.92+cos(a)*0.19),Vec3(x+0.115*sin(a),0.65,0.92+cos(a)*0.115),0.044,EBONY)
        cup(s,x,1.014,1.397,BONE)
        s.put(x,2.742,1.47,0.012,0.879,0.012,EBONY,2,10)
        s.put(x,2.303,1.47,0.409,0.272,0.409,0x876134,2,4)
        s.put(x,2.154,1.47,0.361,0.096,0.361,PAPER,4,3)
    s.put(2.25,1.071,1.538,0.38,0.106,0.38,JADE,12,5)
    for i in range(7):
        var a=Float32(i)*2.399
        s.put(2.25+sin(a)*0.108,1.125+0.051*rnd(i),1.538+cos(a)*0.095,0.103,0.109,0.107,0xE29325,12,3)


def alcove(mut s: Set):
    s.put(3.28,0.20,-2.28,1.94,0.39,2.35,0x72452F,1,1)
    s.put(3.28,0.497,-2.28,1.895,0.262,2.305,0xD6C8B2,3,7)
    s.put(3.28,0.683,-2.004,1.984,0.226,1.931,0xC7BDA2,3,7)
    s.put(3.28,0.773,-1.57,2.015,0.129,0.721,0x54645B,21,7)
    for j in range(2):
        s.put(2.844+Float32(j)*0.857,0.819,-3.082,0.825,0.388,0.512,0xF0DFBF,3,8,0.103*Float32(j),-0.29)
    s.put(2.13,0.292,-2.98,0.434,0.582,0.64,OAK,1,1)
    lantern(s,2.14,0.941,-2.987,0.328,0.419,0.583)
    s.put(3.28,2.054,-3.508,1.588,1.119,0.079,INK,1,1)
    s.put(3.28,2.054,-3.454,1.485,1.021,0.035,BONE,10,0,0,0,0,2)
    s.put(4.417,1.565,-1.74,0.042,2.88,3.38,0x836C4C,1)
    for i in range(11):
        s.put(4.375,1.565,-3.415+Float32(i)*0.331,0.045,2.88,0.021,EBONY,1)
    s.put(3.517,0.015,-0.585,1.535,0.03,0.785,0x9D7149,6)


def illumination(mut s: Set):
    # The first four sources get cached omnidirectional shadows.
    s.light(-2.43,2.393,-1.597,1.36,0.566,0.178)
    s.light(-3.94,1.584,1.03,1.14,0.412,0.119)
    s.light(2.145,0.941,-2.99,1.11,0.414,0.137)
    s.light(2.289,1.746,3.009,1.41,0.654,0.271)
    s.light(1.73,2.071,1.47,0.67,0.322,0.102)
    s.light(2.91,2.071,1.47,0.67,0.322,0.102)
    s.light(1.243,1.41,-1.622,0.31,0.133,0.058)
    s.light(1.249,2.064,-1.622,0.33,0.15,0.056)
    s.light(-1.504,2.556,2.949,0.718,0.352,0.118)


def details(mut s: Set):
    # Enamel-faced station clock seen from the library.
    var cx=Float32(-4.292)
    var cy=Float32(1.881)
    var cz=Float32(2.289)
    for i in range(60):
        var a=Float32(i)*PI/30
        var b=Float32(0.54 if i%5==0 else 0.566)
        s.rod(Vec3(cx,cy+b*cos(a),cz+b*sin(a)),Vec3(cx,cy+0.583*cos(a),cz+0.583*sin(a)),
              Float32(0.018 if i%5==0 else 0.008),BONE)
    for k in range(3):
        # Rest pose for stills. The web renderer rotates each hand around the pin.
        var a=Float32(0.95993 if k==0 else (-1.04720 if k==1 else -3.76991))
        var d=Float32(0.327 if k==0 else (0.476 if k==1 else 0.516))
        var x=cx+0.004+0.016*Float32(k)
        var r=Float32(0.016 if k==0 else (0.011 if k==1 else 0.005))
        var arm=(d-0.075)*0.5
        s.put(x,cy+arm*cos(a),cz+arm*sin(a),2*r,d+0.075,2*r,
              BONE if k!=2 else 0xE35A31,22+k,10,0,a,0,arm)
    s.put(cx+0.046,cy,cz,0.058,0.046,0.058,BRONZE,2,2,0,0,PI/2)
    # A turned-edge runner on the sofa arm and stitched welts.
    for j in range(3):
        var z=-1.711+Float32(j)*0.93
        for y in [Float32(0.352),Float32(0.493)]:
            s.rod(Vec3(-3.119,y,z-0.381),Vec3(-3.119,y,z+0.381),0.009,0xCE8153,3)
    for j in range(3):
        var z=0.619+0.051*Float32(j)
        s.put(-3.485,0.843,z,0.49,0.019,0.079,0x92816A,21,7)
    s.put(-3.48,0.548,0.829,0.5,0.607,0.059,0x96805F,21,9)
    # Bent copper curtain rail and suspended rings.
    s.put(-1.35,3.021,-3.321,0.031,5.97,0.031,BRONZE,2,2,0,0,PI/2)
    for x in [Float32(-3.82),Float32(1.12)]:
        for j in range(7):
            s.put(x+Float32(j-3)*0.086,3.001,-3.321,0.079,0.075,0.079,0xAC834B,2,12,0,0,PI/2)
    # Calendar and utility rail along the kitchen return.
    s.put(4.406,1.687,1.834,0.042,1.076,0.784,0xCCC3AC,10,0,0,0,0,1)
    for y in [Float32(1.133),Float32(2.243)]:
        s.put(4.375,y,1.834,0.051,0.041,0.898,0xAB7441,1)
    s.put(4.372,2.057,0.161,0.056,0.039,1.301,BRONZE,2)
    for j in range(4):
        s.put(4.32,2.048,-0.292+Float32(j)*0.3,0.043,0.121,0.043,BRONZE,2,2,0,0,PI/2)
    s.put(4.283,1.646,0.303,0.517,0.86,0.142,0x786B59,16,9,-PI/2)
    # Sleeping alcove lamps and reading pile.
    s.put(3.242,1.033,-3.451,2.266,0.114,0.15,OAK,1,1)
    s.put(3.242,1.097,-3.484,2.204,0.017,0.046,0xF7AC5B,4)
    for j in range(3):
        s.put(3.95,0.839+Float32(j)*0.034,-1.504,0.233,0.034,0.298,swatch(41+j),11,1,0.211*Float32(j))
    # A hand-finished paper stack beside the tea.
    s.put(-1.391,0.462,-0.659,0.203,0.015,0.126,0xD1B384,1,1,0.23)
    s.put(-1.408,0.479,-0.683,0.011,0.172,0.011,INK,2,10,1.01,PI/2)
