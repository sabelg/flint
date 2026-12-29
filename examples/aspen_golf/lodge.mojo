"""Timber golf and Nordic house. The historic plan is adapted to the measured envelope."""
from flint.core.math import Vec3
from estate import turn, Site, PI, A, INK, BRASS, OAK, IVORY, CEDAR, FIR, rnd
from houses import pendant, window, chair, planter
from capture_fit import BAR_FOV, JERSEY_FOV
from fitted_plan import split_level, patio
from club_rooms import club_rooms, dining_deck
from std.math import sin, cos

def table(mut s:Site,x:Float32,z:Float32):
    s.solid(x,0.766,z,1.46,0.094,0.897,0x8D5D38,1,3)
    for i in [-1,1]:
        var u=x+Float32(i)*0.548
        for j in [-1,1]:
            var v=z+Float32(j)*0.314
            s.put(u,0.368,v,0.077,0.735,0.077,INK,2)
            s.put(x+Float32(i)*0.406,0.824,z+Float32(j)*0.211,0.242,0.026,0.242,IVORY,0,1)
        chair(s,x,0,z+Float32(i)*0.815,Float32(PI if i<0 else 0),0x543928)
    s.put(x,0.966,z,0.114,0.295,0.114,0x547159,2,1)
    s.put(x,1.162,z,0.16,0.152,0.161,0xE3AC70,0,2)
    for i in [-1,1]:
        var a=Float32(i)
        s.put(x+0.48*a,0.913,z+0.08*a,0.077,0.163,0.077,0xA3BBC1,4,1)
        s.put(x+a*0.143,0.838,z+a*0.206,0.065,0.017,0.25,0xEACBBB,8,3,0.23)
        s.put(x+a*0.556,0.829,z+a*0.203,0.017,0.015,0.216,0xE4DDC6,2)

def porch(mut s:Site,t:Float32):
    var z=t*6.44
    for i in range(-5,6):
        var x=Float32(i)*2.775
        if i==0:
            s.solid(0,3.03,z,2.8,1.28,0.21,CEDAR,5)
            for j in [-1,1]:s.put(Float32(j)*1.325,1.235,z,0.15,2.47,0.23,OAK,1)
            continue
        s.solid(x,0.38,z,2.78,0.76,0.21,CEDAR,5)
        s.solid(x,3.22,z,2.78,0.91,0.21,CEDAR,5)
        for j in [-1,1]:s.solid(x+Float32(j)*1.22,1.762,z,0.34,2.03,0.21,CEDAR,5)
        window(s,x,1.76,z,2.1,2.01,0x593724)
    var e=t*9.79
    s.put(0,3.45,e,32.25,0.322,0.318,OAK,1)
    s.put(0,3.875,t*8.25,33,0.18,4.71,0x85563B,6,0,0,t*0.209)
    for i in range(9):
        var x=Float32(i-4)*3.85
        if i==4:continue
        s.solid(x,1.712,e,0.32,3.425,0.32,0x8E5834,1)
        s.put(x,0.292,e,0.52,0.581,0.52,0x9D8B7A,3)
        for j in [-1,1]:
            s.beam(x,2.21,e,x+Float32(j)*1.16,3.38,e,0.193,OAK)
        s.beam(x,2.3,e,x,3.64,z,0.185,OAK)
        s.put(x,3.241,e-t*0.16,0.143,0.215,0.143,0xFFD383,7,1)
    for i in range(2):
        var k=Float32(2*i-1)
        s.put(k*1.512,4.27,t*8.62,3.704,0.24,4.38,0x78422C,6,0,0,0,-k*0.481)
        s.beam(0,4.985,t*10.62,k*3.1,3.406,t*10.62,0.228,OAK)
        s.solid(k*2.65,1.706,t*10.16,0.301,3.42,0.301,OAK,1)
        planter(s,k*2.33,0,t*9.225,0.858)
        var u=k*9.45
        s.solid(u,0.55,t*10.02,12.02,1.10,0.033,0x634330,16,6)
        s.put(u,1.12,t*10.02,12.07,0.085,0.118,OAK,1)
        s.put(u,0.18,t*10.02,12.07,0.07,0.082,INK,2)
        for j in range(6):
            s.put(u+Float32(j)*2.318-5.795,0.578,t*10.037,0.081,1.124,0.099,INK,2)
    s.put(0,4.02,t*10.625,0.186,1.996,0.193,OAK,1)
    s.put(0,3.045,t*6.58,3.63,0.746,0.048,FIR,9,6,Float32(PI if t<0 else 0),0,0,1)

def landing(mut s:Site, face:Float32):
    # Six timber nosings over a continuous grade. The top overlaps the
    # existing deck by 4 cm so walking across the threshold cannot snag.
    s.volume(0,-1.02,face*10.995,2.28,1.02,4.36,2,-face*PI/2)
    for i in range(6):
        var f=Float32(i)
        var y= -1.02+(f+1)*0.17
        var z=face*(11.945-f*0.38)
        s.put(0,(-1.095+y)/2,z,4.51,1.095+y,0.39,0xB99D7C,3)
        s.put(0,y+0.006,z,4.59,0.047,0.425,0xC6AE89,3)
        for j in [-1,1]:
            var x=Float32(j)*2.13
            s.put(x,y+0.507,z,0.041,1.038,0.041,INK,2)
            s.put(x,y+0.556,z-0.17*face,0.034,1.073,0.034,INK,2)
    for j in [-1,1]:
        var x=Float32(j)*2.13
        s.beam(x,0.113,face*12.21,x,1.187,face*9.812,0.083,OAK)
        s.volume(x,-0.031,face*11.044,0.081,1.956,2.336)
        s.put(x,0.009,face*12.18,0.206,0.139,0.209,0xFFDF9C,21,3)
        # Ferns and boulder clusters are split around the stair opening.
        for k in range(36):
            var u=Float32(j)*(2.82+0.351*Float32(k))
            var v=face*(10.53+0.685*rnd(843+k)+0.13*sin(u))
            var r=0.37+0.52*rnd(k+131)
            s.put(u,-0.747,v,r*1.471,r,r*1.081,0xB79678 if k%2 else 0x91806F,3,2,u,0.294,0.136)
            if k%2==0:
                s.put(u,-0.309,v,1.544,1.485,0.024,IVORY,10,6,u,0,0,Float32(3+k%3))

def festoon(mut s:Site,x:Float32,y:Float32,z:Float32,dx:Float32,dz:Float32,n:Int):
    for k in range(n):
        var u=Float32(k)/Float32(n)
        var v=Float32(k+1)/Float32(n)
        var h=y-1.38*u*(1-u)
        s.beam(x+dx*u,h,z+dz*u,x+dx*v,y-1.38*v*(1-v),z+dz*v,0.018,INK,2)
        s.put(x+dx*u,h-0.044,z+dz*u,0.044,0.093,0.049,INK,2)
        s.put(x+dx*u,h-0.113,z+dz*u,0.093,0.115,0.093,0xFFE1AD,21,2)

def clubhouse(mut s:Site):
    var anchor=turn(-0.728,-1.391,A)
    s.lot(anchor.x,anchor.z,36,35,A,0.04)
    s.origin=Vec3(anchor.x,1.06,anchor.z)
    split_level(s)
    for sign in [-1,1]:
        var t=Float32(sign)
        landing(s,t)
        for j in range(8):
            festoon(s,-15.381+Float32(j)*3.845,3.29,10.089*t,3.845,0,7)
        for k in range(18):
            var x=Float32(k)*1.762-14.974
            s.put(x,3.393,t*9.879,0.152,0.16,0.903,0x593926,1)
            s.put(x,3.344,t*10.052,0.071,0.078,0.037,INK,2,1,0,PI/2)
    festoon(s,21.493,3.203,-5.96,0,6.05,11)
    festoon(s,21.493,3.203,0.09,0,6.05,11)
    s.put(-6.618,3.751,0,17.51,0.26,13.51,0xEFD9BF,27)
    for j in [-1,1]:
        var t=Float32(j)
        porch(s,t)
        if j<0:
            s.solid(t*15.28,1.83,0,0.206,3.66,13.07,CEDAR,5)
        else:
            # French doors beside the back bar open onto the east terrace.
            s.solid(15.28,1.83,-1.102,0.206,3.66,3.806,CEDAR,5)
            s.solid(15.28,1.83,4.947,0.206,3.66,3.105,CEDAR,5)
            s.solid(15.28,3.061,2.091,0.206,1.198,2.636,CEDAR,5)
            s.solid(15.28,1.83,-5.814,0.206,3.66,1.441,CEDAR,5)
            s.solid(15.28,3.082,-4.046,0.206,1.152,2.12,CEDAR,5)
            for t2 in [-1,1]:
                s.put(15.28,1.252,-4.045+Float32(t2)*1.037,0.293,2.51,0.114,OAK,1)
            s.put(15.28,2.485,-4.045,0.27,0.123,2.212,IVORY,1)
        for j2 in [-1,1]:
            s.beam(t*15.53,8.886,0,t*15.53,3.852,Float32(j2)*6.91,0.225,0xBC8054)
            s.put(t*15.56,5.503,Float32(j2)*1.443,0.086,1.79,1.628,0x455252,2)
            for u in [-1,1]:
                s.put(t*15.645,5.503,Float32(j2)*1.443+Float32(u)*0.809,0.104,1.997,0.119,OAK,1)
                s.put(t*15.645,5.503+Float32(u)*0.884,Float32(j2)*1.443,0.104,0.114,1.664,OAK,1)
            s.put(t*15.65,5.503,Float32(j2)*1.443,0.119,1.748,0.067,IVORY,1)
        s.put(t*15.537,6.316,0,0.176,5.245,0.184,OAK,1)
        s.put(0,6.465,t*3.727,32.81,0.26,9.58,0x704B39,6,0,0,t*0.627)
        for k in range(28):
            var width=Float32(28-k)*0.501
            s.put(t*15.28,3.835+Float32(k)*0.19,0,0.263,0.195,width,CEDAR,5)
        for k in range(3):
            s.put(Float32(k-1)*1.891,3.488,t*3.125,0.155,0.28,6.643,0x5B3623,1)
        s.put(0,6.275,t*5.94,6.12,2.369,0.36,CEDAR,5)
        s.put(0,7.64,t*5.357,6.721,0.221,2.875,0x79503B,6,0,0,t*0.203)
        for k in [-1,0,1]:
            window(s,Float32(k)*1.821,6.538,t*6.164,1.55,1.254,OAK)
        # Open lobby leading into the pro shop and restaurant.
        for k in [-1,1]:
            s.solid(t*2.07,1.806,Float32(k)*3.862,0.175,3.63,5.051,0xA97850,5)
        s.solid(t*2.07,3.125,0,0.182,1.018,2.692,0xA97850,5)
        s.put(t*1.966,2.918,0,2.375,0.508,0.04,FIR,9,6,t*PI*0.5,0,0,Float32(2 if t<0 else 3))
        for i in [-1,1]:
            s.put(t*1.948,1.724,Float32(i)*3.52,1.937,1.21,0.069,0xB68250,14,0,t*PI/2,0,0,Float32(i)+t*3)
    # Fieldstone chimney and ventilated cap above the ridge.
    s.put(-11.02,7.332,1.34,1.32,7.06,1.33,0x826653,17)
    s.put(-11.02,10.783,1.34,1.543,0.189,1.54,0xA5907D,3)
    for j in [-1,1]:
        s.put(-11.02+Float32(j)*0.38,11.034,1.34,0.43,0.388,0.517,INK,2)
    # White pine truss faces and the covered east dining room.
    s.put(18.192,4.011,0.154,6.736,0.225,13.62,0x864A32,6,0,0,0,-0.203)
    s.put(21.316,3.292,0.097,0.266,0.338,13.52,0x693722,1)
    s.put(21.55,3.368,0.102,0.189,0.228,13.769,0x563728,1)
    for j in range(13):
        var z=Float32(j-6)*1.045
        s.beam(15.29,4.391,z,21.612,3.118,z,0.149,0x955E41)
    for j in [-1,1]:
        var z=Float32(j)*4.002+0.286
        s.solid(21.294,1.61,z,0.235,3.22,0.251,OAK,1)
        s.put(21.294,0.36,z,0.449,0.721,0.458,0x97786A,3)
        s.beam(21.294,2.168,z,19.766,3.6,z,0.165,0x774327)
        for k in [-1,1]:
            s.beam(21.294,2.139,z,21.294,3.21,z+Float32(k)*1.29,0.16,OAK)
        if j<0:
            s.beam(18.664,0.15,-5.413,18.664,3.604,-5.413,0.165,OAK)
        s.put(18.43,3.039,z*1.452,5.71,0.197,0.223,OAK,1)
        if j<0:pendant(s,18.9,3.742,-2.228,0.907)
    patio(s)
    dining_deck(s)
    s.put(-11.02,11.29,1.34,1.552,0.192,1.564,INK,2)
    for i in range(5):
        pendant(s,0,3.608,Float32(i-2)*2.47,0.59)
    club_rooms(s)
    # Ease the overgrown bank down to the retaining wall under the deck.
    for iz in range(370,395):
        for ix in range(251,272):
            var q=turn(Float32(ix-250)*2-s.origin.x,Float32(iz-378)*2-s.origin.z,-A)
            if q.x>15 and q.x<38 and abs(q.z+2.9)<11:
                var brink=max(Float32(0),q.x-26)
                var bed=0.04-min(Float32(0.87),brink*0.227)
                s.ground[iz*869+ix]=min(s.ground[iz*869+ix],bed)
    for i in [-1,1]:
        for j in [-1,1]:
            table(s,Float32(i)*6.2,Float32(j)*8.147)
    # Distinct dining surfaces on the two existing verandas.
    s.put(6.71,0.009,8.177,8.88,0.018,3.58,0xBFA58A,33)
    s.put(7.91,0.009,-8.177,11.31,0.018,3.58,0xBFA58A,33)
    # Restore the patio grade for the freestanding clock.
    s.origin=Vec3(anchor.x,0.18,anchor.z)
    # Four-faced iron course clock.
    var cx=Float32(-4.42)
    var cz=Float32(-13.6)
    s.solid(cx,1.72,cz,0.225,3.734,0.225,FIR,2,1)
    for i in range(5):
        s.put(cx,Float32(i)*0.175-0.09,cz,0.731-Float32(i)*0.081,0.172,0.731-Float32(i)*0.081,FIR,2,1)
    for i in range(4):
        var a=Float32(i)*PI*0.5
        var x=cx-0.511*sin(a)
        var z=cz+0.511*cos(a)
        s.put(x,3.765,z,1.145,0.17,1.145,FIR,2,1,a,PI/2)
        s.put(x-0.092*sin(a),3.765,z+0.092*cos(a),0.97,0.97,0.018,IVORY,11,6,a)
    s.put(cx,4.402,cz,1.55,0.535,1.55,FIR,2,4)
    s.put(cx,4.757,cz,0.163,0.278,0.163,BRASS,2,2)
    for i in range(5):
        var u=Float32(i)
        s.put(cx,2.874+0.048*u,cz,0.325+0.108*u,0.062,0.325+0.108*u,FIR,2,1)
    for i in range(4):
        var a=Float32(i)*PI/2
        s.put(cx-0.61*sin(a),3.765,cz+0.61*cos(a),1.064,0.488,1.064,0xA78D50,2,5,a,PI/2)
    s.put(cx,4.28,cz,1.289,0.097,1.287,0x13312D,2,3)
    s.view(0,1,-9.85,1.67,-19.44,PI-0.608,0.186)
    s.view(0,2,0,1.64,16.2,0,0.167)
    s.origin=Vec3(anchor.x,1.06,anchor.z)
    s.view(0,3,0,1.59,5.5,0,0)
    s.view(0,4,-4.219,1.589,-0.081,-1.494,-0.046)
    s.view(0,5,3.231,1.613,0.211,1.362,0.117)
    s.view(0,6,16.57,1.6,-2.491,1.682,-0.063)
    s.view(0,7,0,1.6,-8.25,-0.37,-0.04)
    s.view(0,15,5.925,1.63,-1.251,2.177,0.039,BAR_FOV)
    s.view(0,17,-9.927,1.62,-0.209,-1.747,-0.022)
    s.view(0,18,7.292,1.613,3.212,-1.713,0.037,JERSEY_FOV)
    s.view(0,19,21.88,1.606,-2.836,1.328,-0.128)
