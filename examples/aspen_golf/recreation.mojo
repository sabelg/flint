"""Summer practice facilities in the rotated site grid. Dimensions are metres."""
from std.math import sin, cos, atan2, sqrt
from flint.core.math import Vec3
from estate import Site, A, PI, FIR, OAK, INK, IVORY, BRASS, turn, rnd
from houses import planter, chair

def court_side(mut s:Site):
    # A low wood kiosk faces the cross walk. The entry and central aisle stay open.
    var p=turn(-75.47,42.62,A)
    s.lot(p.x,p.z,8.26,6.68,A,-0.726)
    s.floor_at(0,0,0,6.32,5.38,0xA48C70,1)
    s.solid(0,1.427,-2.648,6.28,2.854,0.17,0x804E2A,5)
    for side in [-1,1]:
        var t=Float32(side)
        s.solid(t*3.111,1.416,0,0.171,2.832,5.31,0x764328,5)
        s.solid(t*2.069,1.417,2.614,2.152,2.834,0.17,0x865331,5)
        s.put(t*2.08,1.61,2.714,1.67,1.475,0.051,0x3F545A,2)
        for j in [-1,1]:
            var u=Float32(j)
            s.put(t*2.08+u*0.85,1.61,2.764,0.081,1.619,0.095,IVORY,2)
            s.put(t*2.08,1.61+u*0.764,2.766,1.802,0.083,0.091,IVORY,2)
        s.put(t*2.08,1.61,2.761,0.044,1.52,0.077,IVORY,2)
        s.put(t*1.073,1.416,2.747,0.124,2.832,0.136,OAK,1)
        s.put(t*1.31,2.562,2.833,0.19,0.19,0.12,0xFFE5B6,7,2)
        planter(s,t*2.82,0,2.92,0.425)
        for j in range(4):
            var f=Float32(j)
            var x=t*(0.686+f*0.568)
            s.put(x,1.84,-2.479,0.376,0.055,0.526,0xC84F32 if j%2 else IVORY,2,5,0,PI/2)
            s.put(x,1.377,-2.472,0.052,0.406,0.054,INK,2,1)
    for j in range(8):
        var t=Float32(j)
        s.put(t*0.572-2.0,1.016,-1.188,0.267,0.241,0.248,0x304D49 if j%2 else IVORY,8,2)
        s.put(t*0.572-2.0,1.113,-1.049,0.261,0.024,0.228,IVORY if j%2 else 0x324452,8,3)
    for side in [-1,1]:
        var t=Float32(side)
        s.put(2.926*t,1.41,0.375,0.313,0.061,2.868,OAK,1)
        for j in range(7):
            s.put(2.835*t,1.597,Float32(j)*0.346-0.62,0.127,0.338,0.127,0xD7DA47 if j%2 else 0xEBE2CC,2,1)
    s.solid(0,0.509,-1.157,4.066,1.018,0.796,OAK,1,3)
    s.put(0,1.047,-1.157,4.232,0.076,0.873,0xD5C7AF,3)
    s.put(0,2.589,2.719,2.036,0.544,0.132,FIR,9,6,0,0,0,11)
    s.put(0,2.731,0,0.625,0.079,0.625,0xFFEEC7,7,1)
    s.put(0,2.916,0,7.669,0.221,6.507,0x67422B,1)
    s.put(0,3.604,0,9.127,1.324,7.89,0x9E513B,6,10,PI/8)
    s.put(0,4.31,0,0.28,0.135,0.28,INK,2,1)
    s.view(6,1,0,1.6,4.08,0,-0.034)

    # Cross-court lounge, canvas shade, ball machine and steel furniture.
    s.origin=Vec3(0,-0.586,0)
    s.rot=A
    s.floor_at(-79,0,46.41,22.2,3.547,0xC5BBA9,3)
    for i in range(12):
        var u=Float32(i)/11
        s.put(-74.7,3.122-0.84*u*(1-u),45.62+u*2.612,6.154,0.04,0.239,0x1C569F,8,0,0,0.321-0.642*u)
    for j in [-1,1]:
        var x= -74.7+Float32(j)*3.01
        s.put(x,1.572,48.248,0.081,3.144,0.08,INK,2,1)
        s.put(x,1.57,45.68,0.081,3.139,0.08,INK,2,1)
    for i in range(3):
        var x= -73.488-Float32(i)*0.594
        s.put(x,0.397,45.883,0.565,0.154,0.631,0x27394B,8,3)
        s.put(x,0.743,45.645,0.578,0.618,0.148,0x2D3E50,8,3,0,-0.118)
        for j in [-1,1]:
            for k in [-1,1]:
                s.put(x+Float32(j)*0.246,0.189,45.876+Float32(k)*0.249,0.036,0.378,0.036,IVORY,2)
    s.put(-74.1,0.437,46.611,1.14,0.063,0.474,0xB7C6D2,2,3)
    for t in [-1,1]:
        s.put(-74.1+Float32(t)*0.436,0.204,46.609,0.043,0.408,0.387,IVORY,2)
    s.put(-71.532,0.583,47.793,0.538,0.632,0.721,0x068A4D,2,3)
    s.put(-71.532,0.935,47.793,0.666,0.211,0.782,0x079353,2,3)
    for i in range(32):
        s.put(-71.732+Float32(i%5)*0.093,1.054+rnd(i)*0.065,47.536+Float32(i//5)*0.093,0.084,0.084,0.084,0xD6E449,0,2)
    for j in [-1,1]:
        s.put(-71.532+Float32(j)*0.27,0.168,47.726,0.327,0.063,0.327,INK,2,1,0,0,PI/2)
    for j in range(2):
        var x= -80.29-Float32(j)*4.92
        var z=Float32(46.74)
        s.put(x,1.274,z,0.052,2.548,0.052,IVORY,2,1)
        s.put(x,2.536,z,3.426,0.562,3.426,0xD34C39 if j==0 else IVORY,8,10)
        s.put(x,0.738,z,1.014,0.068,1.014,IVORY,2,1)
        for k in [-1,1]:
            chair(s,x,0,z+0.836*Float32(k),PI if k<0 else 0,0x486576)
    s.view(0,20,-69.107,1.594,46.956,-1.47,-0.068)

def practice(mut s:Site):
    s.rot=A
    s.origin=Vec3()
    # The tee line follows the diagonal strip north of the putting greens.
    for j in range(21):
        var x= -102.65+Float32(j)*3.359
        var z= -38.198-Float32(j)*0.283
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        s.put(x,y+0.035,z,2.548,0.08,1.653,0x456E45,8,3,-0.084)
        s.put(x,y+0.084,z-0.654,2.37,0.018,0.16,0x305631,8,0,-0.084)
        s.put(x+1.319,y+0.184,z-0.126,0.376,0.367,0.37,FIR,2,1)
        s.put(x+1.319,y+0.374,z-0.126,0.366,0.038,0.366,0xDBDCCD,2,1)
        for i in range(11):
            var t=Float32(i)*2.4
            s.put(x+1.319+sin(t)*0.117,y+0.397+rnd(i+j)*0.049,z-0.126+cos(t)*0.102,0.053,0.053,0.053,IVORY,2,2)
        s.put(x+0.727,y+0.116,z-0.39,0.053,0.053,0.053,IVORY,2,2)
        # The summer photo shows narrow wooden trestles behind the practice strip.
        var u=x-1.035
        var v=z+1.138
        for t in [-1,1]:
            var bx=u+Float32(t)*0.158
            s.beam(bx,y+0.032,v+0.285,bx,y+0.764,v-0.034,0.044,OAK)
            s.beam(bx,y+0.032,v-0.285,bx,y+0.764,v+0.034,0.044,OAK)
        s.put(u,y+0.757,v,0.384,0.055,0.08,0x7B4B2C,1)
        s.put(u,y+0.325,v,0.328,0.049,0.384,FIR,8)
        s.put(u,y+0.092,v+0.26,0.35,0.046,0.038,OAK,1)
        if j%5==0:
            var bx=u+0.457
            s.put(bx,y+0.502,v,0.298,0.941,0.317,0x313536,8,1,0,0,-0.211)
            s.put(bx,y+0.458,v+0.124,0.214,0.525,0.175,0x88443A,8,3,0,0,-0.211)
            for k in range(8):
                var cx=bx+0.112+0.103*sin(Float32(k)*2.4)
                var cz=v+0.081*cos(Float32(k)*2.4)
                var h=1.206+rnd(k+16)*0.316
                s.beam(cx-0.051,y+0.877,cz,cx+0.067,y+h,cz,0.015,0xB4B8BB,2)
                s.put(cx+0.117,y+h,cz,0.122,0.069,0.055,INK if k%2 else 0xBEC2C2,2,3,0.16*Float32(k))
        if j==10:
            s.view(0,8,x+1.018,y+1.622,z+4.85,-0.257,-0.19)
            for side in [-1,1]:
                s.put(x-0.164,y+0.531,z+1.762+Float32(side)*0.204,0.622,0.97,0.04,FIR,8,0,0,-Float32(side)*0.394)
            s.put(x-0.164,y+0.849,z+1.865,0.575,0.238,0.019,IVORY,9,6,0,-0.394,0,38)
            for k in range(4):
                var f=Float32(k)
                var h=y+0.658-0.121*f
                var zz=z+1.964+f*0.051
                s.put(x-0.311,h,zz,0.099,0.066,0.012,0xD8AD3C if k%2 else 0xC55237,8,0,0,-0.394)
                s.put(x-0.06,h,zz,0.213,0.076,0.018,IVORY,8,0,0,-0.394)
        if j==19:s.view(0,26,x,y+1.64,z+2.275,-1.319,-0.159)
    for j in range(7):
        var x= -83.7+Float32(j)*5.32
        var z= -21.66-0.194*(x+67)+2.37*sin(Float32(j)*3.61)
        if j==0 or j==1:
            x= -111+Float32(j)*8.94
            z= -23.28
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        s.put(x,y+0.015,z,0.154,0.043,0.154,INK,2,1)
        s.put(x,y+0.509,z,0.025,1.017,0.025,IVORY,2,1)
        s.put(x+0.119,y+0.91,z,0.237,0.163,0.019,0xBF322B,13,6)
    for i in range(4):
        var x= -75.4-Float32(i)*5.62
        var z= -99.5-Float32(i)*49.727
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        s.put(x,y+1.371,z,0.058,2.75,0.058,IVORY,2,1)
        s.put(x+0.562,y+2.317,z,1.124,0.611,0.022,0xCE482C if i%2 else 0xF1CA4C,13,6)
    # Eastern range screen follows the surveyed line of poles.
    for i in range(11):
        var x= -30.5-Float32(i)*2.658
        var z= -134.33-Float32(i)*11.09
        var p=turn(x,z,A)
        var y=s.height(p.x,p.z)
        s.put(x,y+5.283,z,0.121,10.61,0.12,0x454949,2,1)
        if i==10:break
        var t=turn(x-2.658,z-11.09,A)
        var dy=s.height(t.x,t.z)-y
        s.beam(x,y+10.5,z,x-2.658,y+dy+10.5,z-11.09,0.055,INK,2)
        s.put(x-1.329,y+5.421+dy/2,z-5.545,11.411,10.103,0.019,0x4F5550,16,6,1.3355)
    for i in range(2):
        var x=Float32(-55.85 if i==0 else -95.66)
        var z=Float32(-12.78 if i==0 else -19.83)
        var p=turn(x,z,A)
        s.view(0,21+i,x,s.height(p.x,p.z)+1.64,z,Float32(-0.878 if i==0 else -1.242),-0.12)
