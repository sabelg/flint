"""Room-specific decorative arts, in metres, in the owning apartment's coordinates."""
from std.math import sin, cos
from flint.core.math import Vec3
from kit import Set, PI, rnd, swatch, LINEN, BONE, EBONY, CHAR, INK
from collection import atelier


def vessel(mut s:Set,x:Float32,y:Float32,z:Float32,scale:Float32,seed:Int):
    # Thrown vase with an oxide lip, distinct cut branches and flower stems.
    var pot=s.finish.paint if seed%3==1 else 0xF1E2C6 if seed%3==2 else 0x58685D
    var tint=0xCC7549 if seed%5==2 else 0xFFDFBE if seed%3==0 else 0xD9AD7E if seed%5==1 else 0xF4EDE4
    var tall=Float32(0.225 if seed%2==1 else 0.197)*scale
    var thick=Float32(0.137 if seed%2==1 else 0.18)*scale
    s.put(x,y+tall*0.5,z,thick,tall,thick,pot,40,20)
    s.put(x,y+tall*0.981,z,thick*0.318,0.009*scale,thick*0.318,s.finish.metal,2,12)
    for j in range(4+seed%3):
        var a=Float32(j)*2.39996+Float32(seed)*0.11
        var r=(0.052+rnd(seed+j)*0.099)*scale
        var h=y+tall+scale*(0.128+0.117*rnd(j+seed+11))
        var u=sin(a);var v=cos(a)
        var top=Vec3(x+u*r,h,z+v*r)
        var root=Vec3(x+0.007*scale*u,y+tall*0.93,z+0.007*scale*v)
        s.rod(root,top,0.004*scale,0x506335,1)
        for k in [-1,1]:
            var b=a+Float32(k)*0.851
            var mid=root+(top-root)*Float32(0.41 if k==1 else 0.718)
            var length=(0.095+0.038*rnd(seed+5*j+k))*scale
            s.put(mid.x+sin(b)*length*0.325,mid.y+0.043*scale,mid.z+cos(b)*length*0.325,
                0.045*scale,length,0.036*scale,0x596F3F if k==1 else 0x79865A,26,26,b,0.933)
        var q=scale*(0.063+0.023*rnd(seed+533+j))
        if seed%4!=3 or j<2:
            s.put(top.x,top.y,top.z,q,0.91*q,q,tint if j%3 else LINEN,43,27,a,0.349*u,0.357*v)
        else:
            s.put(top.x,top.y,top.z,q*0.726,q*1.675,q*0.624,0x597249,26,26,a,0.371)


def book(mut s:Set,x:Float32,y:Float32,z:Float32,scale:Float32,yaw:Float32,tint:Int,cover:Int):
    var w=0.279*scale;var d=0.196*scale
    for sign in [0,1]:
        s.put(x,y+(0.002+0.031*Float32(sign))*scale,z,w,0.005*scale,d,tint,1,1,yaw)
    s.put(x,y+0.0175*scale,z,w-0.009*scale,0.028*scale,d-0.008*scale,0xE7D8BB,5,1,yaw)
    var u=x-0.483*w*cos(yaw);var v=z+0.483*w*sin(yaw)
    s.put(u,y+0.0175*scale,v,0.011*scale,0.035*scale,d,tint,1,1,yaw)
    if cover>=0:
        s.put(x,y+0.0365*scale,z,0.188*scale,0.125*scale,0.002*scale,LINEN,8,0,yaw,-PI/2,0,Float32(cover%9))


def latte(mut s:Set,x:Float32,y:Float32,z:Float32,hand:Float32,tint:Int):
    s.put(x,y+0.011,z,0.165,0.023,0.165,tint,40,23)
    s.put(x,y+0.061,z,0.102,0.097,0.102,tint,40,36)
    s.put(x,y+0.099,z,0.091,0.004,0.091,0x65351D,1,2)
    s.put(x,y+0.101,z,0.083,0.003,0.083,0xBC8147,5,6)
    s.put(x+0.053*hand,y+0.066,z,0.069,0.012,0.057,tint,40,12,0,PI/2)


def votive(mut s:Set,x:Float32,y:Float32,z:Float32,height:Float32,c:Int):
    s.put(x,y+height/2,z,0.085,height,0.085,c,40,2)
    s.put(x,y+height,z,0.084,0.009,0.084,s.finish.metal,2,6)
    s.put(x,y+height+0.001,z,0.076,0.004,0.076,0xFFE3A0,4,2)
    s.put(x,y+height+0.022,z,0.018,0.047,0.018,0xFFD284,4,3,0,0,0.151)


def coffee(mut s:Set,x:Float32,y:Float32,z:Float32,r:Float32):
    var seed=s.theme*10+s.edition
    var brief=atelier(s.theme,s.edition)
    var choice=brief.objects
    var hand=Float32(-1 if seed%3==1 else 1)
    var v=x+hand*r*0.184
    var u=x-hand*r*0.171
    var amount=Float32(0.903 if r<0.954 else 1.096)
    if choice==0 or choice==4:
        # Spun brass tray, espresso service and a single bud arrangement.
        s.put(v,y+0.011,z,0.354,0.019,0.354,s.finish.wood,1,19)
        s.put(v,y+0.025,z,0.361,0.027,0.361,s.finish.metal,2,6)
        latte(s,v-0.037*hand,y+0.022,z+0.059,hand,LINEN)
        votive(s,v+hand*0.044,y+0.021,z-0.084,0.113,s.finish.paint)
        if choice==4:
            book(s,u,y,z-0.012,0.953,0.074,CHAR,seed)
            latte(s,u,y,z+0.189,-hand,0xE0DDD1)
        else:
            vessel(s,u,y,z-0.021,amount,seed)
    elif choice==2:
        # The low fruit bowl is deliberately asymmetric on the coffee table.
        s.put(u,y+0.064,z,0.317,0.127,0.317,0xD6BF95,40,23)
        for k in range(6):
            var a=Float32(k)*1.257
            var radius=Float32(0.078 if k<5 else 0.0)
            var h=y+Float32(0.108 if k<5 else 0.149)
            var bx=u+radius*sin(a);var bz=z+radius*cos(a)
            s.put(bx,h,bz,0.085,0.086,0.084,0xA94229 if k%3 else 0x9C9839,40,3)
            s.put(bx,h+0.042,bz,0.005,0.017,0.005,EBONY,1,10,0,0,0.166)
        book(s,v,y,z+0.061,1.04,0.182,s.finish.wood,-1)
        book(s,v,y+0.036,z+0.061,0.945,-0.12,s.finish.paint,seed+5)
        votive(s,v,y,z-0.146,0.138,LINEN)
    else:
        book(s,v,y,z+0.062,1,0.298,EBONY,-1)
        book(s,v,y+0.037,z+0.067,0.906,-0.115,0x3B5052 if choice==1 else s.finish.accent,seed+2)
        vessel(s,u,y,z+0.009,amount*(1.093 if choice==1 else Float32(0.78)),seed+44)
        votive(s,x+0.061*hand,y,z-0.167,0.128,s.finish.metal)
        if choice==3:
            votive(s,x+0.177*hand,y,z-0.183,0.087,0xE8D1AE)


def curl_chair(mut s:Set,x:Float32,z:Float32,face:Float32,side:Float32,c:Int):
    # Curved wraparound lounge shell with a recessed swivel and loose seat.
    var a=Float32(0 if face>0 else PI)+face*side*0.254
    var u=cos(a);var v=-sin(a)
    s.block(x,z,0.701,0.743)
    s.put(x,0.078,z,0.653,0.147,0.653,s.finish.wood,1,2)
    s.put(x,0.162,z,0.687,0.031,0.687,s.finish.metal,2,2)
    s.put(x,0.281,z,0.759,0.239,0.759,c,35,18,a)
    s.put(x,0.558,z,0.897,0.818,0.884,c,35,17,a)
    s.put(x+0.076*u,0.429,z+0.076*v,0.758,0.21,0.739,c,35,18,a)
    s.put(x-0.135*u,0.692,z-0.135*v,0.457,0.397,0.183,s.finish.accent if side<0 else LINEN,22,21,a+PI/2,-0.183,side*0.148)


def tailored_arm(mut s:Set,x:Float32,z:Float32,face:Float32):
    var brief=atelier(s.theme,s.edition)
    var hand=Float32(-1 if brief.objects==3 or brief.objects==4 else 1)
    var cloth=s.finish.paint if brief.bedding==4 else s.finish.accent
    var v=z+hand
    var u=x+face*0.087
    var yaw=Float32(PI if hand*s.side<0 else 0)
    s.put(u,0.544,v,0.673,0.55,0.354,cloth,39,28,yaw)
    if brief.lounge==1 or brief.lounge==4:
        s.put(x+face*0.231,0.654,z-0.359*hand,0.506,0.231,0.229,s.finish.paint if brief.lounge==1 else BONE,22,29,face*PI/2,0,0,0)


def reading_light(mut s:Set,x:Float32,z:Float32,a:Float32,t:Float32,model:Int):
    var metal=s.finish.metal
    var base=x-a*0.061
    s.put(base,0.592,z,0.197,0.029,0.197,s.finish.wood,1,2)
    s.put(base,0.615,z,0.177,0.018,0.177,metal,2,2)
    if model==2:
        # Turned column alternating alabaster and brass.
        s.put(base,0.86,z,0.034,0.482,0.034,metal,2,2)
        for j in range(3):
            var d=Float32(0.157)-0.027*Float32(j)
            s.put(base,0.695+Float32(j)*0.124,z,d,0.111,d,0xE8D6BC,28,3)
        s.put(base,1.169,z,0.343,0.325,0.342,0xFFE7C0,4,19)
        for i in [-1,1]:
            s.put(base,1.169+0.157*Float32(i),z,0.351,0.017,0.351,metal,2,6)
        s.put(base,1.341,z,0.064,0.041,0.065,metal,2,3)
    elif model==3:
        # Counterbalanced arm and knurled hinge. The reflector faces the bed.
        var foot=Vec3(base,0.618,z)
        var elbow=Vec3(base-0.095*a,1.081,z+0.104*t)
        var top=Vec3(base+0.087*a,1.298,z-0.143*t)
        s.rod(foot,elbow,0.022,metal)
        s.rod(elbow,top,0.022,metal)
        s.put(elbow.x,elbow.y,elbow.z,0.079,0.066,0.066,metal,2,2,0,0,PI/2)
        s.put(top.x,top.y,top.z,0.069,0.079,0.067,metal,2,3)
        s.put(top.x,1.211,top.z-0.03*t,0.242,0.167,0.242,CHAR,2,4,0,t*0.313)
        s.put(top.x,1.133,top.z-0.055*t,0.219,0.032,0.219,0xFFE8BB,4,2,0,t*0.313)
        s.put(top.x,1.128,top.z-0.057*t,0.239,0.017,0.239,metal,2,6,0,t*0.313)
    else:
        # Mushroom shade with a brass reveal and a frosted diffuser underneath.
        s.put(base,0.797,z,0.14,0.365,0.14,s.finish.top,28,4)
        s.put(base,0.984,z,0.101,0.068,0.101,metal,2,2)
        s.put(base,1.059,z,0.349,0.196,0.349,0xFFEBBD,4,3)
        s.put(base,1.129,z,0.366,0.164,0.366,metal,2,3)
        s.put(base,1.102,z,0.368,0.032,0.368,metal,2,6)


def shelf_display(mut s:Set,x:Float32,y:Float32,z:Float32,face:Float32):
    var seed=10*s.theme+s.edition
    var t=Float32(1 if seed%2==0 else -1)
    var u=x+face*0.081
    s.put(u,y-0.022,z,0.228,0.046,2.354,s.finish.wood,1,1)
    s.put(u+face*0.108,y-0.035,z,0.016,0.009,2.35,s.finish.metal,2,1)
    for k in [-1,1]:
        s.put(u,y-0.062,z+0.789*Float32(k),0.198,0.053,0.034,s.finish.metal,2,1)
    vessel(s,u,y,z+t*0.929,0.853,seed+33)
    for j in range(4+seed%4):
        var v=z-t*(1.082-0.047*Float32(j))
        var height=0.152+0.125*rnd(j+seed*391)
        s.put(u,y+0.5*height,v,0.168,height,0.045,swatch(j+seed),1,1)
        s.put(u+face*0.084,y+height*0.738,v,0.003,0.012,0.036,s.finish.metal,2)
    s.put(u,y+0.107,z-t*0.612,0.147,0.218,0.147,0x8C805F if seed%2 else LINEN,40,20)
    s.put(u,y+0.055,z-t*0.461,0.131,0.114,0.131,s.finish.paint,40,20)


def bedside_clock(mut s:Set,x:Float32,y:Float32,z:Float32,face:Float32):
    # Shallow brass travel clock. The face and hands are modeled separately
    # from the bezel, preserving the recess when seen from the side.
    var metal=s.finish.metal
    var centre=y+0.109
    for k in [-1,1]:
        s.put(x,y+0.019,z+0.048*Float32(k),0.059,0.038,0.023,metal,2,1)
    s.put(x,centre,z,0.183,0.061,0.183,CHAR,2,2,0,0,PI/2)
    s.put(x+face*0.032,centre,z,0.185,0.024,0.185,metal,2,6,0,0,PI/2)
    s.put(x+face*0.032,centre,z,0.169,0.007,0.169,LINEN,0,19,0,0,PI/2)
    s.put(x,centre+0.094,z,0.042,0.019,0.042,metal,2,2)
    var p=x+face*0.038
    for k in range(12):
        var angle=PI*Float32(k)/6
        var h=sin(angle);var v=cos(angle)
        var lo=Float32(0.057 if k%3==0 else 0.067)
        s.rod(Vec3(p,centre+h*lo,z+v*lo),Vec3(p,centre+h*0.076,z+v*0.076),0.005,INK)
    var hand=p+face*0.003
    s.rod(Vec3(hand,centre,z),Vec3(hand,centre+0.031,z+0.053),0.008,INK)
    s.rod(Vec3(hand,centre,z),Vec3(hand,centre+0.024,z-0.036),0.011,INK)
    s.put(hand+face*0.003,centre,z,0.014,0.014,0.014,metal,2,11)


def wall_console(mut s:Set,x:Float32,z:Float32,seed:Int):
    # Hang the storage against the bathroom return. A recessed kick and closed
    # back prevent light leaks through the lower cupboards.
    var wood=s.finish.wood
    var trim=s.finish.metal
    s.solid(x,0.462,z+0.186,1.703,0.754,0.357,wood,1,1)
    s.put(x,0.071,z+0.172,1.571,0.142,0.312,EBONY,1,1)
    for k in range(3):
        var u=x+0.555*Float32(k-1)
        s.put(u,0.457,z+0.374,0.549,0.699,0.029,s.finish.paint if seed%3==2 else wood,19,1)
        s.put(u,0.692,z+0.393,0.166,0.019,0.025,trim,2,1)
    s.put(x,0.863,z+0.191,1.754,0.049,0.412,s.finish.top,28,1)
    var left=Float32(1 if seed%2 else -1)
    vessel(s,x-0.567*left,0.89,z+0.184,1.109,seed)
    book(s,x+0.126*left,0.889,z+0.192,1.24,0.087,CHAR,-1)
    book(s,x+0.126*left,0.933,z+0.192,1.121,-0.071,wood,seed+2)
    s.put(x+left*0.585,0.913,z+0.201,0.17,0.051,0.17,trim,2,2)
    s.put(x+left*0.585,1.109,z+0.201,0.031,0.355,0.031,trim,2,2)
    s.put(x+left*0.585,1.337,z+0.201,0.293,0.267,0.293,0xFFDAA7,4,4)
    s.put(x+left*0.585,1.204,z+0.201,0.299,0.011,0.299,trim,2,6)
    s.put(x+left*0.585,1.473,z+0.201,0.213,0.016,0.213,trim,2,6)
    s.light(x+left*0.585,1.337,z+0.337,0.697,0.421,0.231)


def window_dressing(mut s:Set,x:Float32,z:Float32,w:Float32):
    var brief=atelier(s.theme,s.edition)
    var fascia=s.finish.wood if brief.headboard%2 else s.finish.paint
    var valance=brief.luminaire==0 or brief.luminaire==5 or brief.lounge==5
    if valance:
        # Stepped crown and a matching fabric pelmet over the double track.
        s.put(x,2.553,z-0.364,w+0.146,0.239,0.149,fascia,1,1)
        s.put(x,2.675,z-0.366,w+0.227,0.034,0.192,s.finish.wood,1,1)
        s.put(x,2.449,z-0.442,w+0.141,0.013,0.017,s.finish.metal,2,1)
        for k in [-1,1]:
            s.put(x+Float32(k)*(w*0.5+0.053),2.554,z-0.193,0.046,0.235,0.331,fascia,1,1)
    if brief.luminaire==2 or brief.headboard==2:
        # A lifted Roman shade leaves over 2.1 m of clear height at the slider.
        for i in range(4):
            var y=2.416-0.072*Float32(i)
            s.put(x,y,z-0.108-0.027*Float32(i),w-0.274,0.113,0.061,
                0xD7C5A4 if brief.headboard==2 else LINEN,5,7)
        s.put(x,2.154,z-0.212,w-0.279,0.024,0.025,fascia,1,1)
    elif brief.lounge==1 or brief.lounge==3:
        # Split timber shutter leaves nested outside the drapes.
        for k in [-1,1]:
            var t=Float32(k)
            var u=x+(w*0.5+0.273)*t
            s.put(u,1.255,z-0.156,0.449,2.362,0.038,fascia,19)
            for hand in [-1,1]:
                s.put(u+Float32(hand)*0.219,1.254,z-0.187,0.044,2.368,0.029,s.finish.wood,1,1)
            for j in range(13):
                s.put(u,0.157+Float32(j)*0.183,z-0.181,0.404,0.162,0.028,fascia,1,1,0,0.243)


def indoor_tree(mut s:Set,x:Float32,z:Float32,scale:Float32,seed:Int):
    # A narrow crown keeps the branches inside the jamb. A shared trunk forks
    # into live ends. Each leaf stalk meets a branch rather than the pot base.
    var paint=0xD3C5AE if seed%2 else 0x665141
    s.solid(x,0.254*scale,z,0.46*scale,0.51*scale,0.46*scale,paint,40,5)
    s.put(x,0.502*scale,z,0.464*scale,0.036*scale,0.464*scale,paint,40,6)
    s.put(x,0.517*scale,z,0.421*scale,0.018*scale,0.421*scale,0x403127,1,2)
    var top=Vec3(x+0.039*scale,1.198*scale,z+0.023*scale)
    s.rod(Vec3(x,0.513*scale,z),top,0.043*scale,0x614936,1)
    for j in range(5):
        var theta=Float32(j)*2.399963+Float32(seed)*0.517
        var radius=scale*(0.192+0.123*rnd(j+seed*119))
        var root=top-Vec3(0.011*scale,scale*(0.387-0.096*Float32(j)),0.006*scale)
        var end=Vec3(x+radius*sin(theta),scale*(1.34+0.129*Float32(j)),z+radius*cos(theta))
        s.rod(root,end,0.019*scale,0x694733,1)
        for k in range(5):
            var a=theta+Float32(k)*2.39996
            var point=root+(end-root)*(0.353+0.162*Float32(k))
            var tip=point+Vec3(sin(a)*0.109,0.076,cos(a)*0.109)*scale
            s.rod(point,tip,0.007*scale,0x5F6431,1)
            var width=0.144+0.037*rnd(seed+39*j+k)
            s.put(tip.x,tip.y,tip.z,scale*width,scale*(0.224+0.048*rnd(seed+k)),scale*0.086,
                0x476536 if k%2 else 0x617D42,26,26,a,0.674+0.557*rnd(k+seed*7))


def entry_trim(mut s:Set):
    # Leave the sliding pocket clear at both edges. The inner latch follows
    # the same offset as its exterior counterpart so the two travel together.
    for j in [-1,1]:
        s.put(0.67*Float32(j),1.226,0.098,0.094,2.451,0.051,s.finish.wood,1,1)
    s.put(0,2.469,0.107,1.437,0.105,0.063,s.finish.wood,1,1)
    s.put(-1.437,0.091,0.106,1.415,0.176,0.056,s.finish.wood,1,1)
    s.put(-0.872,1.257,0.107,0.134,0.183,0.034,0xD1BAA2,0,1)
    s.put(-0.872,1.264,0.131,0.071,0.112,0.022,LINEN,0,1)


def cushion_pair(mut s:Set,x:Float32,y:Float32,z:Float32,w:Float32,h:Float32,
                 d:Float32,c:Int,a:Float32,pitch:Float32=0,roll:Float32=0):
    # The ivory-edged cord is a separate, silhouette-bearing part. It shares
    # the foam transform and is never moved independently by room layouts.
    s.put(x,y,z,w,h,d,c,35,33,a,pitch,roll)
    s.put(x,y,z,w,h,d,c,39,34,a,pitch,roll)
