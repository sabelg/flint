"""Apartment schedule transcribed from the guest map and 2023 suite inventory."""
from portals import door_leaf, hall_frame, slider_case
from balcony import balcony_detail
from residence import durant_plan, suite_hall, short_hall, cooper_plan, wet_room, return_wall, cloak, studio_core, cross_bed
from collection import room_key, palette, atelier
from atelier import wall_console, window_dressing, entry_trim, curl_chair
from std.math import sin, cos
from joinery import seating, gallery, ceiling, feature, finish_room
from flint.core.math import Vec3
from kit import Set, STEP, PI, PLASTER, WALNUT, CHAR, BRICK, TRIM, LINEN, BRONZE, SNOW, EBONY, INK, OAK, rnd, swatch
from interior import sofa, chair, bed, plant, art, bath, fire, spot, warm, kitchen, table, pendant

def rail(mut s:Set,x:Float32,z:Float32,w:Float32):
    s.solid(x,0.389,z,w,0.755,0.108,0x414A53,19)
    s.put(x,1.008,z,w+0.06,0.065,0.124,CHAR,2)
    s.put(x,1.056,z,w+0.062,0.042,0.137,SNOW,11,1)
    for i in range(5):
        s.put(x+w*Float32(i-2)*0.247,0.88,z,0.046,0.24,0.048,CHAR,2)

def terrace(mut s:Set,x:Float32,z:Float32,w:Float32,ground:Bool):
    var r=w*0.5
    s.put(x,-0.106,z+0.91,w,0.212,1.96,0x524B43,18)
    rail(s,x,z+1.81,w)
    # Layered steel fascia, cap flashing and timber soffit.
    s.put(x,-0.125,z+1.889,w+0.116,0.217,0.123,0x20282F,2,1)
    s.put(x,0.047,z+1.89,w+0.093,0.069,0.095,0x5D6468,2)
    s.put(x,0.736,z+1.824,w+0.085,0.098,0.151,0x2C343C,2,1)
    s.put(x,-0.227,z+0.886,w-0.086,0.048,1.772,0x936A4F,1)
    for j in [-1,1]:
        var u=x+Float32(j)*(r-0.169)
        s.put(u,-0.272,z+0.952,0.125,0.132,1.907,CHAR,2,1)
        s.put(u,0.45,z+1.87,0.096,0.975,0.095,0x292E31,2)
        s.put(u,1.41,z+0.136,0.16,0.47,0.165,0x3A3026,2,1)
        s.put(u,1.394,z+0.23,0.066,0.292,0.046,0xFFD197,4)
    if not ground and s.edition%3!=1:
        # A bronze window box hung outside the railing. The deck stays walkable.
        var span=min(Float32(2.076),w*0.449)
        var hue=0xD42563 if s.theme%3==0 else 0xF4E2BA if s.theme%3==1 else 0xAA70CC
        var dx=Float32(-0.603 if s.edition%2==1 else 0.369)
        s.put(x+dx,0.767,z+2.011,span,0.246,0.269,0x694C35,1,1)
        s.put(x+dx,0.895,z+2.011,span+0.044,0.034,0.305,0x3C3631,2)
        s.put(x+dx,0.953,z+2.011,span,0.122,0.316,SNOW,11,7)
        for j in range(13):
            var t=Float32(j)
            var q=x+dx+(t-6)*span/13
            var h=0.947+0.169*rnd(j+s.theme*31)
            s.put(q,h-0.04,z+2.056,0.359,0.397,0.293,0x598233,30,16,t,0.261+t*0.114,0.231,0.659)
            for k in range(3):
                var ang=t*1.781+Float32(k)*2.094
                var rgb=hue if (j+k)%6 else LINEN
                var size=0.059+0.046*rnd(j*17+k)
                s.put(q+0.061*cos(ang),h+0.049*sin(ang),z+2.041+0.077*sin(ang),size,size*0.94,size,rgb,33,27,ang,0.637*cos(ang),-0.562*sin(ang))
            s.put(q,h-0.044,z+2.117,0.243,0.275,0.249,0x49672F,30,16,0.629*sin(t),0.061,0.522,0.736)
            if j%2==0:
                s.put(q,0.813,z+2.157,0.249,0.542,0.179,0x587C3C,30,16,0,0.26,0.262*sin(t),0.5)
    if not ground:
        s.put(x+r-0.654,0.614,z+0.739,0.635,0.08,0.636,0x48352C,1,2)
        s.put(x+r-0.654,0.294,z+0.739,0.075,0.581,0.075,CHAR,2,10)
        s.put(x+r-0.654,0.04,z+0.739,0.431,0.038,0.431,CHAR,2,2)
        s.block(x+r-0.654,z+0.739,0.596,0.596)
    for a in [-1,1]:
        var u=x+Float32(a)*r
        s.solid(u,0.381,z+0.91,0.092,0.758,1.83,TRIM,19)
        s.put(u,1.014,z+0.91,0.105,0.072,1.88,TRIM,2)
        s.put(u,0.88,z+0.047,0.05,0.258,0.051,CHAR,2)
        s.put(u,1.059,z+0.91,0.118,0.031,1.88,SNOW,11)
    s.put(x,2.779,z,w,0.47,0.235,CHAR,19)
    s.put(x,2.482,z+0.02,w,0.13,0.26,TRIM,2)
    s.put(x,2.755,z-0.149,w,0.497,0.091,PLASTER,20)
    s.put(x,2.469,z-0.219,w+0.234,0.126,0.142,WALNUT,1,1)
    s.put(x,2.454,z+0.158,w,0.025,0.073,0x80664F,2)
    s.put(x,0.057,z,w,0.021,0.111,0xC8B292,2)
    for a in [-1,1]:
        var u=x+Float32(a)*(r-0.051)
        s.solid(u,1.25,z,0.105,2.5,0.176,CHAR,2)
        s.put(u,2.38,z-0.151,0.531,0.05,0.087,EBONY,1)
        var drop=0.59+0.248*rnd(Int(s.offset.z*8+s.offset.y*41+s.offset.x*11)+a)
        var drape_tone=0xB9B1A4 if s.offset.x>0 else 0xBCAB98
        s.put(u-Float32(a)*0.203,1.207,z-0.248,drop,2.391,0.341,drape_tone,5,9)
        for j in range(6):
            var eyelet=u-Float32(a)*(0.203+drop*(Float32(j)*0.151-0.378))
            s.put(eyelet,2.389,z-0.263,0.077,0.031,0.075,BRONZE,2,12,0,0,PI/2)
        s.put(u-Float32(a)*0.364,2.415,z-0.234,1.179,0.028,0.028,BRONZE,2,1)
        s.put(u-Float32(a)*0.427,1.212,z-0.141,drop*0.863,2.355,0.144,0xEEE9D9,5,9)
        s.put(u-Float32(a)*0.429,2.438,z-0.231,1.194,0.064,0.216,0x6D5436,2,1)
        s.put(x+Float32(a)*r*0.53,1.074,z-0.126,0.061,0.331,0.064,BRONZE,2,1)
        for k in [-1,1]:
            s.put(x+Float32(a)*r*0.53,1.074+Float32(k)*0.143,z-0.075,0.049,0.036,0.115,TRIM,2)
        s.solid(x+Float32(a)*r*0.526,1.25,z,0.054,2.5,0.096,CHAR,2)
        s.block(x+Float32(a)*r*0.752,z,r*0.49,0.072)
        s.put(x+Float32(a)*r*0.752,1.24,z,r*0.48,2.4,0.02,0xCCDDED,27)
    s.put(x,0.022,z,w,0.044,0.166,TRIM,2)
    s.put(x,1.207,z,w*0.51,2.405,0.054,0xACBECD,27,0,0,0,0,1)
    window_dressing(s,x,z,w)
    slider_case(s,x,z,w)
    chair(s,x-r+0.608,z+0.828,1.26,0x8B8478)
    if ground:
        plant(s,x+r-0.41,z+0.759,0.74)
    balcony_detail(s,x,z,w,ground)

def entrance(mut s:Set,w:Float32,n:Int):
    for a in [-1,1]:
        var t=Float32(a)
        s.solid(t*(w*0.25+0.311),1.5,0,w*0.5-0.622,3,0.16,PLASTER,20)
        s.put(t*(w*0.25+0.42),0.081,-0.106,w*0.5-0.84,0.16,0.064,EBONY,1)
        s.put(t*(w*0.25+0.42),1.247,-0.106,w*0.5-0.84,0.069,0.064,0x786A5A,1)
    s.put(0,2.713,0,1.26,0.574,0.182,s.finish.wood,1)
    door_leaf(s)
    hall_frame(s)
    s.put(1.132,1.513,-0.111,0.443,0.21,0.049,BRONZE,2,1)
    s.sign(1.132,1.513,-0.141,0.412,0.182,n)
    s.put(0,0.025,0,1.243,0.044,0.222,s.finish.metal,2)
    art(s,-w*0.306,1.849,-0.129,0.625,0.806,n,2)

def studio(mut s:Set,w:Float32,d:Float32,n:Int,cloth:Int,wood:Int):
    var r=w*0.5
    var split=w>9
    var slot=cooper_plan(n)
    var core=slot//11
    var plan=slot%11 if not split else -1
    kitchen(s,-r+0.493,1.692,wood)
    var hand=Float32(1)
    if split:
        wet_room(s,r-1.27,1.582,-1,n==418)
        bath(s,-r+3.641,1.582,1)
        # The closed bathroom return forms the dining alcove.
        art(s,-r+3.628,1.746,3.032,1.342,0.973,n+5)
        s.put(-r+3.628,2.409,3.127,1.187,0.064,0.185,s.finish.metal,2,1)
        s.put(-r+3.628,2.373,3.177,1.147,0.018,0.059,0xFFDE97,4)
        warm(s,-r+3.628,2.214,3.412,0.648)
        if n==220:
            return_wall(s,0,5.595,0.14,4.962)
            cloak(s,1.667,0.492,1.368,0.819,-1)
        elif n==314:
            return_wall(s,0,4.903,0.14,3.628)
            return_wall(s,1.025,3.144,2.143,0.135)
            return_wall(s,0,7.914,0.14,0.316)
        else:
            return_wall(s,0,5.921,0.14,4.308)
            return_wall(s,1.164,3.812,2.374,0.132,True)
            cloak(s,2.594,1.431,0.61,2.476,-1)

        bed(s,r-1.19,5.413,cloth,wood)
        fire(s,0.255,5.7,1)
        fire(s,-r+0.297,6.792,1)
        seating(s,-0.778,5.263,-1,1.659,1.08)
        gallery(s,-0.125,1.816,5.263,-1)
        feature(s,r-0.104,5.413,-1,3.972)
        table(s,-4.471,4.52,1,0.768)
        chair(s,-5.27,4.52,PI/2,cloth)
        chair(s,-3.697,4.52,-PI/2,cloth)
        pendant(s,-4.471,4.52)
        spot(s,2.066,4.016)
    else:
        var back=studio_core(s,n,core,plan)
        hand=Float32(-1 if plan==3 or plan==5 or plan==7 or plan==10 else 1)
        var b=hand
        var axial=plan==8 or plan==9
        var early_fire=plan==2 or plan==3 or plan==9
        var hearth=Float32(4.207 if early_fire else 6.913)
        var lounge=Float32(6.331 if early_fire else 4.841)
        var sleeper=Float32(5.767 if plan==4 or plan==5 else 5.226 if plan==6 or plan==7 else 5.46)
        if plan==1:
            return_wall(s,1.977,7.249,1.935,0.12,True)
        if plan==4 or plan==5:
            # An entry-side dressing recess with a cased return.
            return_wall(s,b*1.876,3.983,2.117,0.128)
            return_wall(s,b*0.826,3.807,0.11,0.413)
            art(s,b*1.832,1.829,4.078,1.203,0.624,n+3)
        if plan==6 or plan==7:
            return_wall(s,b*1.751,7.082,2.369,0.135)
            return_wall(s,b*0.622,6.197,0.103,1.684,True)
            art(s,b*1.829,1.818,6.982,1.296,0.767,n+1,2)
        if axial:
            cross_bed(s,back+1.245,cloth,wood)
            # Linen picture wall opposite the aisle. Short warm light rail,
            # backed with lacquered hardwood and a narrow brass reveal.
            feature(s,r-0.104,5.882,-1,3.153)
            art(s,r-0.174,1.846,5.931,1.699,0.936,n+6,-1)
            s.put(r-0.256,2.447,5.931,0.294,0.041,1.274,s.finish.metal,2,1)
            s.put(r-0.369,2.419,5.931,0.043,0.021,1.228,0xFFDF9E,4)
            warm(s,r-0.519,2.276,5.931,0.486)
            if plan==9:
                return_wall(s,0.156,back+1.796,0.113,1.633,True)
        else:
            feature(s,b*(r-0.104),sleeper,-b,3.376)
            bed(s,b*(r-1.181),sleeper,cloth,wood,-b)
        if plan==10:
            return_wall(s,1.728,back+0.135,2.382,0.134)
            sofa(s,1.721,back+0.756,0,s.finish.sofa,cloth)
            table(s,1.506,back+2.059,0.904,0.414)
            art(s,1.718,1.891,back+0.239,1.588,0.846,n)
            feature(s,r-0.104,5.281,-1,2.576)
        else:
            feature(s,-b*(r-0.104),lounge,b,2.667)
            seating(s,-b*(r-0.605),lounge,b,1.395,0.859)
            gallery(s,-b*(r-0.168),1.796,lounge,b)
        fire(s,-b*(r-0.304),hearth,b,1.268 if early_fire else Float32(1.373))
        s.put(-1.97,0.958,3.081,1.986,0.089,0.527,0xCFB9A2,28,1)
        # Small breakfast setting, outside the sink cutout.
        s.put(-1.526,1.011,3.073,0.366,0.012,0.306,0x827562,5,1,0.089)
        s.put(-1.578,1.037,3.057,0.201,0.039,0.201,LINEN,40,23)
        s.put(-1.555,1.094,3.047,0.109,0.104,0.109,0x415857,40,36)
        s.put(-1.555,1.135,3.047,0.094,0.007,0.094,0x4F2E1A,1,2)
        s.put(-1.493,1.098,3.047,0.073,0.018,0.079,0x415857,40,12,0,PI/2)
        s.put(-1.244,1.011,3.094,0.104,0.014,0.245,0xEAD9BD,5,1,-0.151)
        s.put(-1.244,1.024,3.094,0.019,0.012,0.182,0xC9B99A,41,1,-0.151)
        s.solid(-1.704,0.45,2.93,1.002,0.90,0.414,wood,19)
        pendant(s,-1.467,2.949)
        chair(s,-1.318,2.294,0,cloth)
    s.put(hand*(-r+1.99),0.013,5.041,3.574,0.023,3.131,0xCBB8A0,9)
    if plan==9:
        s.visits.append(s.pt(0.809,1.419,7.302))
        s.visits.append(s.pt(-2.292,1.198,5.477))
    elif plan==6 or plan==7:
        s.visits.append(s.pt(hand*0.161,1.397,7.383))
        s.visits.append(s.pt(-hand*1.948,1.267,4.885))
    elif plan==8:
        s.visits.append(s.pt(-0.628,1.426,7.343))
        s.visits.append(s.pt(1.247,1.183,4.618))
    elif plan==10:
        s.visits.append(s.pt(-0.248,1.454,7.411))
        s.visits.append(s.pt(1.819,1.176,4.317))
    elif plan==4 or plan==5 or plan==1 or plan==2 or plan==3:
        s.visits.append(s.pt(hand*0.306,1.437,7.212))
        s.visits.append(s.pt(-hand*1.687,1.225,4.784))
    elif n==202 or n==223 or n==322:
        s.visits.append(s.pt(-0.199,1.471,6.995))
        s.visits.append(s.pt(1.674 if n==322 else Float32(-1.754),1.273,4.97))
    elif split:
        s.visits.append(s.pt(-1.098,1.54,7.252))
        s.visits.append(s.pt(-4.56,1.173,3.873))
    elif s.edition==0 or s.edition==1 or s.edition==4 or s.edition==6:
        s.visits.append(s.pt(hand*0.268,1.519,3.286))
        s.visits.append(s.pt(hand*Float32(-1.354 if s.edition==6 else -0.679),1.184,6.418))
    elif s.edition==2 or s.edition==5 or s.edition==8:
        s.visits.append(s.pt(hand*0.131,1.469,7.382))
        s.visits.append(s.pt(-1.889*hand,1.183,4.737))
    else:
        s.visits.append(s.pt(-0.294*hand,1.497,3.539))
        s.visits.append(s.pt(1.307*hand,1.227,5.942))
    spot(s,0,1.597,1.639)
    spot(s,-r+2.182,5.788,1.829)
    plant(s,hand*(r-0.508),d-0.59,0.883)

def family(mut s:Set,w:Float32,d:Float32,n:Int,beds:Int,cloth:Int,wood:Int):
    var r=w/2
    if d<9:
        bed(s,r-1.176,5.182,cloth,wood)
        wet_room(s,r-1.212,1.666,-1,n==112 or n==136 or n==124)
        short_hall(s,n)
        kitchen(s,-r+0.51,1.79,wood)
        seating(s,-0.219,4.79,-1,1.651,0.84)
        gallery(s,0.394,1.756,4.764,-1)
        feature(s,r-0.104,5.182,-1,3.961)
        s.put(-1.842,0.019,5.034,3.171,0.031,3.141,LINEN,9)
        s.visits.append(s.pt(-2.772,1.46,3.514))
        s.visits.append(s.pt(-0.657,1.27,5.621))
        fire(s,-r+0.31,6.477,1,1.368)
        spot(s,0,2);spot(s,-1.92,4.691)
        return
    for i in [-1,1]:
        var a=Float32(i)
        var x=a*(r-1.22)
        var typ=durant_plan(n)
        var style=typ//10 if i<0 else typ%10
        if i==1 or beds>=2:
            bed(s,x,2.11,cloth,wood,-a)
            suite_hall(s,r,a,style)
            art(s,a*1.916,1.76,0.126,1.091,0.619,n+i)
            spot(s,a*1.532,2.817,1.54)
        else:
            chair(s,x,2.27,0.711,cloth)
            table(s,x+0.475,3.298,0.901,0.446)
            plant(s,x,0.666)
            art(s,-r+0.171,1.731,2.064,1.223,0.859,n,1)
        if beds>=3 and (i==1 or beds>=4):
            bed(s,a*(r-1.182),9.162,cloth,wood,-a)
            bath(s,a*(r-4.185),5.713,-a)
            s.solid(a*(r-2.688),1.5,9.66,0.117,3,3.036,PLASTER,20)
            s.solid(a*(r-1.354),1.5,11.15,2.724,3,0.127,PLASTER,20)
            spot(s,a*(r-1.87),9.916)
    if beds<3 and n!=130 and not (beds==2 and durant_plan(n)%4==2 and w>7):
        var sidewall=r-1.22
        var wall_face=Float32(7.101)
        wall_console(s,sidewall,wall_face,n)
        var brief=atelier(s.theme,s.edition)
        if brief.bedding%2==0:
            art(s,sidewall,1.936,wall_face+0.039,1.217,0.808,n)
        else:
            for j in [-1,1]:
                art(s,sidewall+Float32(j)*0.339,1.946,wall_face+0.039,0.431,0.883,n+3*j)
    spot(s,0,1.117);spot(s,0,5.618)
    var left=Float32(-2.753 if beds>=4 else -r+0.524)
    var right=Float32(r-3.391 if beds>=3 else r-0.661)
    if beds>=3:
        s.visits.append(s.pt(0.031 if beds==4 else Float32(-2.547),1.536,9.749))
        s.visits.append(s.pt(3.378 if beds==4 else Float32(1.771),1.218,11.719))
    elif n==130:
        s.visits.append(s.pt(-1.327,1.471,12.478))
        s.visits.append(s.pt(2.904,1.313,11.598))
    elif durant_plan(n)%4==1 and n!=123:
        s.visits.append(s.pt(1.587,1.41,12.536))
        s.visits.append(s.pt(-1.825,1.255,9.385))
    elif durant_plan(n)%4==3:
        s.visits.append(s.pt(1.819,1.341,9.603))
        s.visits.append(s.pt(-2.911,1.411,11.807))
    elif s.edition%3==2:
        s.visits.append(s.pt(-1.336,1.48,12.429))
        s.visits.append(s.pt(2.485,1.246,10.619))
    elif s.edition%3==1:
        s.visits.append(s.pt(1.451,1.535,8.652))
        s.visits.append(s.pt(-1.337,1.274,11.652))
    else:
        s.visits.append(s.pt(0.178,1.539,7.712))
        s.visits.append(s.pt(0.889,1.23,11.639))
    var dining=durant_plan(n)%4 if beds==2 and n!=130 and w>7 else 0
    if dining==1:
        # Pass-through with a low sill and bronze-edged overhead cupboards.
        return_wall(s,-r+0.216,10.318,0.217,0.192)
        return_wall(s,-r+1.512,10.318,0.14,0.192)
        s.solid(-r+0.881,0.462,10.318,1.115,0.924,0.171,wood,19)
        s.put(-r+0.878,0.961,10.318,1.621,0.075,0.413,s.finish.top,28,1)
        s.put(-r+0.846,2.592,10.318,1.333,0.811,0.219,wood,19,1)
        s.put(-r+0.846,2.155,10.318,1.243,0.033,0.183,0xFFDF9C,4)
    elif dining==2:
        return_wall(s,r-1.306,8.059,0.128,1.877,True)
        return_wall(s,r-0.724,8.943,1.268,0.123)
        art(s,r-0.726,1.752,9.031,0.811,0.695,n+4)
    elif dining==3:
        return_wall(s,-r+0.752,10.372,1.283,0.15)
        return_wall(s,-r+1.328,9.944,0.13,0.749,True)
        art(s,-r+0.731,1.882,10.478,0.802,0.676,n)
    kitchen(s,left,8.654,wood)
    table(s,left+1.933,8.804,1.129,0.75)
    for j in [-1,1]:
        chair(s,left+1.933,8.804+Float32(j)*0.879,0 if j<0 else PI,cloth)
    pendant(s,left+1.933,8.804)
    if n==130:
        bath(s,3.018,8.594,-1)
        sofa(s,1.121,9.42,-PI/2,0x907869,cloth)
        s.solid(2.584,1.5,10.64,3.371,3,0.112,PLASTER,20)
        s.put(2.574,0.571,10.719,3.312,1.136,0.036,wood,19)
        s.put(2.574,1.148,10.731,3.314,0.065,0.083,wood,1)
        art(s,2.437,1.894,10.746,1.489,0.821,5)
        art(s,2.456,1.834,10.544,1.338,0.823,3,2)
    if beds<3:
        s.put(0,0.016,d-2.092,4.936,0.03,3.615,0xBDA48D,9)
        if n==130:
            feature(s,r-0.104,d-1.378,-1,2.524)
            art(s,r-0.183,1.854,d-1.378,1.679,0.819,6,-1)
        else:
            feature(s,r-0.104,d-1.971,-1,3.411)
            gallery(s,r-0.173,1.828,d-1.971,-1)
        if s.edition!=3 and s.edition!=5 and s.edition!=9:
            s.put(r-0.296,2.615,d-1.971,0.328,0.062,1.196,BRONZE,2,1)
            s.put(r-0.399,2.575,d-1.971,0.065,0.014,1.107,0xFFDA8F,4)
            warm(s,r-0.561,2.266,d-1.971,0.624)
        if n!=130:
            s.put(r-0.411,0.956,d-3.625,0.041,1.829,0.041,BRONZE,2,2)
            s.put(r-0.411,0.061,d-3.625,0.436,0.094,0.436,0x362B21,1,19)
            s.put(r-0.411,1.847,d-3.625,0.419,0.336,0.419,0xFFE0AC,4,4)
            warm(s,r-0.413,1.864,d-3.625,0.841)
    else:
        s.put(-r+1.744,0.016,d-1.814,2.984,0.03,2.891,0xBD9C81,9)
    fire(s,-r+0.326,d-1.441,1,1.87)
    seating(s,right,d-Float32(1.464 if n==130 else 1.904),-1,1.598,1.086)
    if beds<3 and n%3==0 and n!=130:
        curl_chair(s,-1.818,d-2.477,1,-1,s.finish.sofa)
    else:
        chair(s,-1.71,d-2.675,1.261,cloth)
    spot(s,0,d-2.198,2.114);spot(s,right-0.218,8.286)
    if n!=130:
        plant(s,r-0.534,d-0.521)
    if beds>=3:
        for k in [-1,1]:
            if k<0 and beds==3:
                continue
            var t=Float32(k)
            var wall=t*(r-2.688)
            s.put(wall-t*0.072,0.874,9.636,0.061,1.73,2.963,wood,19)
            s.put(wall-t*0.101,0.105,9.66,0.071,0.177,3.018,EBONY,1,1)
            s.put(wall-t*0.075,2.633,9.66,0.086,0.65,2.971,wood,1)
            s.put(wall-t*0.105,2.045,9.66,0.091,1.15,2.973,wood,19)
            art(s,wall-t*0.169,1.68,9.68,1.891,1.106,8 if k>0 else 3,-t)
            s.put(wall-t*0.223,2.395,9.68,0.289,0.059,1.501,BRONZE,2,1)
            s.put(wall-t*0.321,2.358,9.68,0.069,0.014,1.446,0xFFE3AE,4)
            warm(s,wall-t*0.553,2.106,9.68,0.806)
        # Shelved reading wall and an additional seating group in the long suites.
        var end=r-1.41
        art(s,end,1.88,11.278,1.904,0.746,n+7)
        s.solid(end,0.412,11.418,2.146,0.824,0.354,wood,19,1)
        for j in range(9):
            s.put(end-0.934+Float32(j)*0.087,0.941,11.416,0.075,0.233+rnd(j)*0.074,0.214,swatch(j+n),0,1)
        warm(s,end,2.314,11.724,1.354)
        pendant(s,right-1.361,11.754,0.534)
        s.put(right-1.901,0.022,11.55,4.611,0.031,2.891,0xBAAD93,9)
        s.put(right-1.719,2.877,11.511,4.362,0.176,0.212,wood,1,1)
        if beds==4:
            s.put(0.798,2.812,11.489,0.141,0.151,3.547,wood,1,1)
            s.put(4.663,2.812,11.489,0.141,0.151,3.547,wood,1,1)
            plant(s,4.559,10.018,1.091)
            plant(s,-4.418,10.41,1.054)
        if beds==4:
            sofa(s,0.36,11.512,PI/2,0xC7B195,0x74392A)
            art(s,-end,1.876,11.278,1.92,0.78,n+8)
            s.put(-1.511,0.957,6.944,1.683,0.133,0.477,0xF4EAE0,28,1)
            s.solid(-1.511,0.445,6.934,1.531,0.89,0.392,OAK,19)
            plant(s,1.758,6.082,1.105)
        else:
            chair(s,-0.773,10.075,0.223,0x87523C)
        # A vertical print over the nightstand leaves the bed access clear.
        art(s,r-0.176,1.994,3.523,0.729,0.836,n+2,-1)

def unit(mut s:Set,n:Int,x:Float32,f:Int,z:Float32,a:Float32,w:Float32,d:Float32,beds:Int):
    s.at(x,Float32(f)*STEP,z,a)
    s.rooms.append(s.offset)
    s.rooms.append(Vec3(Float32(n),a*d,w))
    var r=w*0.5
    var key=room_key(n)
    s.identities.append(key)
    s.theme=key//10
    s.edition=key%10
    s.finish=palette(s.theme)
    var wood=s.finish.wood
    var cloth=s.finish.accent
    var first=len(s.items)
    s.put(0,-0.062,d/2,w,0.124,d,s.finish.floor,6)
    s.put(0,3.062,d/2,w,0.124,d,LINEN,20)
    for j in [-1,1]:
        var u=Float32(j)*(r-0.052)
        s.solid(u,1.5,d/2,0.103,3,d,PLASTER,20)
        s.put(u-Float32(j)*0.066,0.078,d/2,0.06,0.156,d,wood,1)
        s.put(u-Float32(j)*0.078,2.935,d/2,0.087,0.131,d,wood,1)
    entrance(s,w,n)
    if n>=200:
        entry_trim(s)
        if w<9 and cooper_plan(n)<44:
            art(s,-1.533,1.689,0.123,0.854,1.059,n*3+2)
    ceiling(s,w,d)
    var count=2 if w>9 else 1
    var m=w/Float32(count)
    for j in range(count):
        var u=-r+m*(Float32(j)+0.5)
        var bw=m*0.677
        terrace(s,u,d,bw,f==0)
        for k in [-1,1]:
            var v=u+Float32(k)*(m+bw)*0.25
            s.solid(v,1.5,d,(m-bw)/2,3,0.232,0x464954,19)
            s.put(v,1.5,d-0.126,(m-bw)/2,3,0.032,PLASTER,20)
        warm(s,u,2.787,d+0.713,0.464)
        s.put(u,2.955,d+0.751,0.139,0.082,0.139,0xFFD688,4,2)
    if n>=200:
        studio(s,w,d,n,cloth,wood)
    else:
        family(s,w,d,n,beds,cloth,wood)
    finish_room(s,first)
    s.theme=-1
    s.edition=-1
    s.at()

def schedule(mut s:Set):
    for f in range(1,4):
        for side in [-1,1]:
            for j in range(12):
                var n=(f+1)*100+((18-j) if side<0 else ((19+j) if j<6 else (j-5)))
                if n==219 or n==313 or n==417:
                    continue
                var x=Float32(j)*6.1-33.55+Float32(-3.2 if j<6 else 3.2)
                var double=n==220 or n==314 or n==418
                if double:
                    x+=Float32(-3.05 if n==220 else 3.05)
                unit(s,n,x,f,20+Float32(side)*1.1,Float32(side),Float32(12.2 if double else 6.1),8.1,1 if double else 0)
    for f in range(3):
        for j in range(10):
            var n=(102 if f==0 else 114 if f==1 else 126)+j
            if f==0 and j>=6:
                if j==6:
                    unit(s,110,-15.2,f,-13,-1,15.2,13.4,4)
                continue
            var x=34.2-Float32(j)*7.6
            var w=Float32(7.6)
            if f==2:
                if j==0:
                    x+=1.96
                    w+=3.92
                if j==4:
                    x-=0.54
                    w+=1.08
                if j==5:
                    x-=0.54
                    w-=1.08
            unit(s,n,x,f,-13,-1,w,13.4,3 if n==126 else 1 if n==123 else 2)
        if f<2:
            unit(s,101 if f==0 else 112,34.2,f,-10.44,1,7.6,8.1,1)
        if f>0:
            unit(s,124 if f==1 else 136,-34.2,f,-10.44,1,7.6,8.1,1)
