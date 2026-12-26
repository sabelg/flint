"""Clubhouse in metres. Historic lease areas constrain the public footprint.
Private furnishings, stair rise and inferred room depths are design choices.
"""
from std.math import sin, cos, sqrt
from estate import Site, A, PI, OAK, IVORY, INK, FIR, BRASS, turn
from houses import chair, pendant, planter

comptime EAST=Float32(11.18)
comptime CUT=Float32(2.40)
comptime HALF=Float32(6.31)
comptime COLOR=0xC99D70

def check_plan() raises:
    var dining=(EAST-2.20)*(HALF*2)-CUT*CUT*0.5
    var kitchen=(15.24-EAST)*(6.31+3.10)+(20.60-15.24)*(6.31+1.18)
    var back=Float32(8.88*3.58)
    # Pond deck, kitchen-side strip, entry apron and covered frontage.
    var front=Float32(6.456*8.14-1.45*1.45+4.837*2.408+2.917*6.307+11.31*3.58)
    if abs(dining-1190*0.09290304)>0.35 or abs(kitchen-845*0.09290304)>0.45:
        raise Error("lease area discrepancy")
    if abs(back-342*0.09290304)>0.2 or abs(front-1302*0.09290304)>0.65:
        raise Error("patio area discrepancy")
    print("Dining, kitchen, patios (m2)",dining,kitchen,front,back)

def partition(mut s:Site,x:Float32,z:Float32,w:Float32,d:Float32):
    s.solid(x,1.798,z,w,3.596,d,COLOR,30)
    s.put(x,0.08,z,w+0.031,0.16,d+0.031,0x563B29,1)
    s.put(x,2.49,z,w+0.021,0.097,d+0.021,OAK,1)

def plaque(mut s:Site,x:Float32,z:Float32,n:Int,a:Float32=0):
    s.put(x,2.403,z,1.16,0.342,0.039,FIR,9,6,a,0,0,Float32(n))

def slab(mut s:Site,x0:Float32,x1:Float32,z0:Float32,z1:Float32,finish:Int):
    s.floor_at((x0+x1)*0.5,0,(z0+z1)*0.5,x1-x0,z1-z0,0xA77B54)
    if finish!=0:s.put((x0+x1)/2,0.008,(z0+z1)/2,x1-x0,0.016,z1-z0,0xAD926E,finish)

def split_level(mut s:Site):
    # Split both structural floor and carpet around the stair opening.
    slab(s,-15.763,15.763,-9.895,2.25,0)
    slab(s,-15.763,15.763,5.55,9.895,0)
    slab(s,-15.763,-7.75,2.25,5.55,0)
    slab(s,-3.32,15.763,2.25,5.55,0)
    for side in [-1,1]:
        var t=Float32(side)
        s.put(0,-1.37,t*9.74,31.49,2.34,0.22,0x9E846A,17)
        s.put(t*15.62,-1.37,0,0.22,2.34,19.68,0x9E846A,17)
    # Cut the ground grid below the lower workroom and its retaining walls.
    for j in range(365,389):
        for i in range(236,260):
            var q=turn(Float32(i-250)*2-s.origin.x,Float32(j-378)*2-s.origin.z,-A)
            if q.x > -13.61 and q.x<1.6 and q.z > -4.63 and q.z<9.21:
                s.ground[j*869+i]= -2.45
    s.floor_at(-5.99,-3.06,2.41,9.18,7.46,0xB1A48B,3)
    for side in [-1,1]:
        var t=Float32(side)
        s.solid(-5.99,-1.616,2.41+t*3.67,9.21,2.91,0.16,0xD5C4A6,27)
        s.solid(-5.99+t*4.51,-1.616,2.41,0.16,2.91,7.428,0xD5C4A6,27)
    # Two flights and a landing. The run is along X in the collision format.
    s.floor_at(-7.016,-1.53,3.9,1.506,3.28,0xBD9676)
    for i in range(2):
        var upper=i==1
        var z=Float32(3.06 if upper else 4.74)
        var y=Float32(-1.53 if upper else -3.06)
        var dir=Float32(1 if upper else -1)
        var x0=Float32(-4.8)-dir*1.48
        s.volume(-4.80,y,z,2.96,1.53,1.51,2,Float32(0 if upper else PI))
        for j in range(9):
            var u=Float32(j)+0.5
            var x=x0+dir*u*2.96/9
            var h=y+u*0.17
            s.put(x,h,z,0.334,0.17,1.545,0xB48763,1)
            s.put(x-dir*0.15,h+0.082,z,0.042,0.022,1.531,0x493726,2)
            s.put(x,h+0.482,z+dir*0.765,0.034,1.064,0.034,INK,2)
        s.beam(x0,y+1.017,z+dir*0.765,x0+dir*2.96,y+2.547,z+dir*0.765,0.069,OAK)
    # Guard the opening on three sides. Leave both landings accessible.
    for z in [Float32(2.215),Float32(5.585)]:
        s.solid(-5.547,0.542,z,4.483,1.083,0.09,INK,16,6)
        s.put(-5.547,1.102,z,4.53,0.078,0.124,OAK,1)
    s.solid(-7.78,0.537,3.90,0.107,1.075,3.45,INK,16)
    s.put(-7.78,1.102,3.9,0.121,0.078,3.46,OAK,1)
    s.solid(-3.31,0.537,4.725,0.102,1.076,1.701,INK,16)
    s.put(-3.31,1.102,4.725,0.127,0.078,1.712,OAK,1)
    # Lower workbench and 13.38 m² storage bay, visible through the return.
    s.solid(-8.58,-1.613,1.91,3.99,2.896,0.145,0x9D825D,30)
    s.solid(-6.52,-1.613,-0.315,0.144,2.896,1.86,0x9D825D,30)
    for i in range(6):
        var x= -9.96+Float32(i)*0.537
        for j in range(4):
            var y= -2.81+Float32(j)*0.547
            s.put(x,y,-0.831,0.532,0.051,0.66,INK,2)
            s.put(x,y+0.231,-0.861,0.491,0.406,0.534,0xBB9962 if i%2 else 0x987147,8,3)
            s.put(x,y+0.225,-0.588,0.277,0.104,0.014,IVORY,0)
    s.solid(-4.18,-2.6,-0.766,4.267,0.915,0.841,0x82674C,25)
    s.put(-4.18,-2.111,-0.752,4.32,0.077,0.881,0xD9B589,26)
    s.put(-4.18,-1.279,-1.079,4.226,1.402,0.073,0x645044,25)
    for i in range(15):
        var x= -5.991+Float32(i)*0.252
        s.put(x,-1.385,-0.986,0.031,0.676,0.027,0xD3D1C6,2,1)
        s.put(x,-1.652,-0.984,0.086,0.254,0.055,0xAA4328 if i%2 else INK,8,3)
        s.put(x+0.057,-1.052,-0.98,0.148,0.071,0.081,0xCCCCCE,2,3)
    for i in range(3):
        s.put(-8.69+Float32(i)*2.928,-0.281,0.808,1.30,0.095,0.378,0xFFEDD2,29,3,0,0,0,0.63)
    s.view(0,30,-2.418,-1.46,3.625,-0.527,-0.086)

def shop_core(mut s:Site):
    # Individually accessible office, stock, and changing bays behind the rails.
    for x in [Float32(-15.1),Float32(-12.48),Float32(-10.22),Float32(-8.105)]:
        partition(s,x,4.57,0.118,3.48)
    for i in range(3):
        var x=Float32(-13.81 if i==0 else (-11.35 if i==1 else -9.16))
        var w=Float32(2.621 if i==0 else (2.26 if i==1 else 2.105))
        for j in [-1,1]:
            partition(s,x+Float32(j)*(w+1.138)/4,2.88,(w-1.138)/2,0.139)
        s.put(x,2.963,2.88,1.18,1.249,0.153,COLOR,30)
        plaque(s,x,2.785,39+i if i<2 else 19,PI)
        pendant(s,x,3.588,4.759,0.665)
        if i==0:
            s.solid(x,0.374,5.683,2.021,0.75,0.771,OAK,1)
            s.put(x,1.132,5.71,0.918,0.581,0.086,INK,2,3)
            chair(s,x,0,4.769,PI,0x496357)
        elif i==1:
            for j in range(5):
                var y=Float32(j)*0.485+0.397
                s.put(x,y,5.725,2.162,0.061,0.69,OAK,1)
                for k in range(4):
                    s.put(x+Float32(k)*0.489-0.74,y+0.199,5.738,0.438,0.33,0.461,0xB39668,8,3)
        else:
            s.put(x,1.508,6.166,1.106,2.018,0.067,0x9AABA7,31)
            s.solid(x,0.248,5.586,1.24,0.496,0.57,0x826244,1,3)
            for j in range(7):
                s.put(x-0.924+Float32(j)*0.067,1.29,3.038,0.081,2.5,0.161,0x722D39,28,1)
    # A pair of washrooms facing the shared north passage from the foyer.
    for i in range(2):
        var x= -6.91+Float32(i)*2.961
        partition(s,x-1.48,-4.972,0.124,2.886)
        for j in [-1,1]:
            partition(s,x+Float32(j)*1.015,-3.536,0.934,0.118)
        s.put(x,2.964,-3.536,1.128,1.292,0.143,COLOR,30)
        plaque(s,x,-3.426,7)
        s.solid(x-0.591,0.46,-5.646,1.182,0.92,0.723,0x5D5141,1)
        s.put(x-0.591,0.926,-5.646,0.786,0.147,0.48,IVORY,0,1)
        s.put(x-0.591,1.731,-6.097,1.037,1.091,0.048,0xADC2C1,31)
        s.put(x+0.805,0.26,-5.462,0.553,0.519,0.684,IVORY,0,1)
        s.put(x+0.805,0.651,-5.853,0.579,0.803,0.326,IVORY,0,3)
        pendant(s,x,3.56,-4.943,0.622)
    partition(s,-2.486,-4.972,0.124,2.886)
    s.view(0,31,-10.729,1.6,0.486,2.634,-0.047)

def service_wing(mut s:Site):
    # Clipped dining corner and leaf pair. The angled threshold is flush
    # with a passage through the old end bay to the outdoor tables.
    for j in range(32):
        var dz=CUT/32
        var x1=EAST-CUT+dz*(Float32(j)+0.5)
        s.put((x1+2.20)/2,0.009,-HALF+(Float32(j)+0.5)*dz,x1-2.20,0.018,dz,0x776550,24)
    s.put((EAST+2.20)/2,0.009,CUT/2,EAST-2.20,0.018,HALF*2-CUT,0x776550,24)
    var cx=EAST-CUT/2
    var cz= -HALF+CUT/2
    for j in [-1,1]:
        var t=Float32(j)
        var v=turn(t*1.274,0,PI/4)
        s.solid(cx+v.x,1.78,cz+v.z,0.859,3.56,0.148,COLOR,30,0,PI/4)
        s.put(cx+v.x,1.574,cz+v.z,0.684,1.771,0.159,0x608889,4,0,PI/4)
        v=turn(t*0.831,0,PI/4)
        s.put(cx+v.x,1.21,cz+v.z,0.116,2.42,0.201,OAK,1,0,PI/4)
    s.put(cx,3.04,cz,1.72,1.242,0.16,COLOR,30,0,PI/4)
    s.put(cx,0.022,cz,1.66,0.044,0.176,BRASS,2,0,PI/4)
    # Opening from dining into prep just beyond the end of the bar.
    partition(s,EAST,2.506,0.159,7.649)
    for i in range(23):
        var z=Float32(i-11)*0.546
        var h=max(Float32(0.06),2.412-abs(z)*0.379)
        s.put(EAST,3.512+h/2,z,0.127,h,0.554,0xBB7C61,27)
    partition(s,EAST,-3.467,0.159,0.898)
    s.put(EAST,2.94,-2.166,0.159,1.341,1.751,OAK,1)
    partition(s,13.21,-3.10,4.06,0.142)
    s.floor_at(17.952,0,2.564,5.391,7.49,0xA0967B,3)
    s.put(18.11,-0.907,2.568,5.124,1.519,7.423,0x8C7963,17)
    partition(s,17.95,-1.18,5.41,0.145)
    partition(s,17.95,6.31,5.41,0.145)
    partition(s,20.60,2.56,0.154,7.64)
    s.put(13.191,3.634,1.628,4.102,0.185,9.681,0xF0E0C3,27)
    s.put(17.934,3.287,2.574,5.475,0.162,7.551,0xF0E0C3,27)
    # Wainscot, a menu board and a sill along the service wall of the passage.
    s.put(17.962,0.523,-1.264,5.536,1.042,0.077,0x70412C,5)
    s.put(17.962,1.067,-1.298,5.536,0.096,0.164,OAK,1)
    s.put(18.731,1.926,-1.292,1.806,0.846,0.074,OAK,1)
    s.put(18.731,1.926,-1.336,1.715,0.767,0.041,FIR,9,6,PI,0,0,252)
    for side in [-1,1]:
        planter(s,18.731+Float32(side)*1.168,0,-1.506,0.517)
    s.put(20.641,1.332,1.415,0.099,2.667,4.896,0x845037,5)
    # Insulated cooler and small office. Both doors open to the prep line.
    for i in range(2):
        var z=Float32(-0.69 if i==0 else 5.394)
        partition(s,15.25,z,0.126,Float32(1.02 if i==0 else 1.92))
        var f=Float32(0.999 if i==0 else 3.249)
        partition(s,19.355,f,2.495,0.112)
        partition(s,15.863,f,1.147,0.112)
        s.put(17.284,3.058,f,1.714,1.135,0.139,INK,2)
        s.put(17.284,2.641,f+Float32(0.08 if i==0 else -0.08),1.58,0.309,0.041,FIR,9,6,Float32(0 if i==0 else PI),0,0,Float32(10 if i==0 else 39))
    s.solid(19.991,0.496,4.904,0.702,0.992,2.471,OAK,1)
    chair(s,18.992,0,4.81,PI/2,0x42474A)
    s.put(19.946,1.346,4.876,0.104,0.66,1.04,INK,2,3)
    for j in range(5):
        var y=Float32(j)*0.479+0.308
        s.put(18.018,y,-0.693,4.671,0.048,0.54,0xA0A3A0,2)
        for k in range(8):
            s.put(16.118+Float32(k)*0.549,y+0.217,-0.692,0.458,0.364,0.411,0x9E703D if k%2 else 0xACBAA1,8,3)
    for x in [Float32(12.77),Float32(17.476)]:
        for z in [Float32(-0.362),Float32(2.472),Float32(5.127)]:
            s.put(x,Float32(3.491 if x<15 else 3.14),z,0.528,0.083,1.281,0xF9F0D0,29,3,0,0,0,0.712)
    for j in range(4):
        var z=Float32(j)*1.732-0.31
        s.solid(11.785,0.459,z,0.882,0.918,1.704,0xA7A9A2,2,3)
        s.put(11.803,0.978,z,0.946,0.089,1.721,0xDBDEDB,2)
        s.put(11.635,2.14,z,0.931,0.344,1.732,0xB9B6A8,2,3)
        s.put(11.886,1.95,z,0.187,0.044,1.671,0xFFF4DC,29)
        for k in range(3):
            var v=z+Float32(k-1)*0.515
            s.put(11.78,1.022,v,0.391,0.056,0.391,INK,2,1)
            s.put(12.242,0.796,v,0.061,0.119,0.119,INK,2,1,0,0,PI/2)
            if k==1:s.put(11.793,1.141,v,0.32,0.211,0.32,0xA6A394,2,1)
    s.view(0,32,13.014,1.612,-2.218,PI-0.071,-0.134)
    s.view(0,33,17.075,1.622,2.903,0.036,-0.126)

def patio(mut s:Site):
    # The entry apron connects a service-side strip and clipped deck. All
    # landing surfaces follow the same outline as their rails and stone base.
    for q in [(Float32(15.763),Float32(20.60),Float32(-3.588),Float32(-1.18)),
              (Float32(15.763),Float32(18.68),Float32(-9.895),Float32(-3.588))]:
        var x=(q[0]+q[1])/2
        var z=(q[2]+q[3])/2
        s.floor_at(x,0,z,q[1]-q[0],q[3]-q[2],0x916544)
        s.put(x,0.016,z,q[1]-q[0],0.032,q[3]-q[2],0xC39F8B,33)
        s.put(x,-1.277,z,q[1]-q[0],2.25,q[3]-q[2],0x8A7866,17)
    # Rest the handrail on the edge of the covered apron.
    s.solid(18.679,0.54,-6.757,6.344,1.08,0.065,INK,16,6,PI/2)
    s.put(18.679,1.084,-6.757,0.089,0.087,6.354,OAK,1)
    for j in range(5):s.put(18.679,0.551,-3.608-Float32(j)*1.56,0.085,1.1,0.088,INK,2)
    s.solid(17.192,0.537,-9.876,2.953,1.073,0.065,INK,16,6)
    s.put(17.192,1.083,-9.876,3.023,0.088,0.127,OAK,1)
    var mid=Float32(0.482)
    for i in range(49):
        var t=Float32(i-24)
        var d=Float32(5.24 if i==24 else 1.45/24)
        var z=mid
        var inset=Float32(0)
        if i!=24:
            inset=(abs(t)-0.5)*d
            z+=Float32(-1 if i<24 else 1)*(2.62+inset)
        var w=6.456-inset
        var center=20.60+w/2
        s.floor_at(center,0,z,w,d,0x916544)
        s.put(center,0.016,z,w,0.032,d,0xC39F8B,33)
        s.put(center,-1.277,z,w,2.25,d,0x8A7866,17)
    for side in [-1,1]:
        var t=Float32(side)
        var e=mid+t*4.07
        var start=Float32(18.68 if side<0 else 20.60)
        var span=25.606-start
        s.solid(start+span/2,0.538,e,span,1.076,0.059,0x4A433A,16,6)
        s.put(start+span/2,1.081,e,span,0.089,0.125,OAK,1)
        for j in range(6):
            s.put(start+span*Float32(j)/5,0.544,e,0.081,1.082,0.091,INK,2)
        s.solid(26.331,0.535,mid+t*3.345,2.054,1.069,0.086,INK,16,6,-t*PI/4)
        s.put(26.331,1.083,mid+t*3.345,2.087,0.082,0.131,OAK,1,0,-t*PI/4)
        planter(s,25.248,0,mid+t*3.682,0.498)
    s.solid(27.05,0.54,mid,0.083,1.08,5.25,INK,16)
    s.put(27.05,1.083,mid,0.139,0.082,5.274,OAK,1)
    for i in range(6):
        s.put(27.05,0.542,mid+Float32(i)*1.047-2.62,0.084,1.087,0.084,INK,2)
