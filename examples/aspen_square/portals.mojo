"""Fitted entry doors, hall lights and layered interior window casings."""
from std.math import atan2, sqrt, sin, cos
from kit import Set, PI, CHAR, EBONY, LINEN


def door_leaf(mut s:Set):
    # All moving pieces fit in the same shallow pocket, even the raised beads.
    var wood=s.finish.wood
    var trim=s.finish.metal
    var a=s.theme
    var b=s.edition
    var inside=s.finish.paint if a%3==0 else s.finish.floor
    var shoulder=Float32(0.72)+Float32(b%5)*0.193
    var active=Float32(0.763 if b<5 else 0.972)
    s.put(0,1.216,0,1.246,2.433,0.071,wood,15)
    for hand in [-1,1]:
        var z=Float32(hand)
        # The guest corridor uses walnut, smoked oak and cherry across the
        # property. The inside veneer belongs to the individual residence.
        var veneers:List[Int]=[0x57321D,0x51301C,0x693E25,0x6A4129,0x6D492A]
        var panel=inside if hand>0 else veneers[(a+b*3)%5]
        var inlay=s.finish.wall if hand>0 else veneers[(a+b*3+2)%5]
        # Ten different rail and stile arrangements. Top and bottom fields
        # have complementary panel rhythms, with a shadow bead at each end.
        var split=0.123*Float32((a%3)-1)
        for i in range(2):
            var n=1+(a%4 if i==1 else a//4)
            var bot=Float32(0.139) if i==0 else shoulder+0.052
            var top=shoulder-0.046 if i==0 else Float32(2.324)
            var ht=top-bot
            var span=active/Float32(n)
            var mid=(bot+top)/2
            for j in range(n):
                var dx=Float32(0) if n==1 else split*span
                var x=span*(Float32(j)+0.5-Float32(n)*0.5)
                var left=x-span/2+(dx if j!=0 else 0)
                var right=x+span/2+(dx if j!=n-1 else 0)
                x=(left+right)/2
                s.put(x,mid,z*0.04,right-left-0.032,ht,0.014,EBONY,15,1)
                s.put(x,mid,z*0.049,right-left-0.056,ht-0.026,0.014,panel,15,1)
                if (a==4 or a==8) and i==1:
                    # A pair of narrow inner brass flutes.
                    for k in [-1,1]:
                        s.put(x+Float32(k)*0.099,mid,z*0.058,0.012,ht-0.068,0.008,trim,25,1)
        s.put(0,shoulder,z*0.045,active+0.038,0.016,0.025,trim,25,1)
        if b<5:
            for k in [-1,1]:
                s.put(Float32(k)*0.501,1.206,z*0.039,0.072,2.212,0.019,inlay,15,1)
        else:
            s.put(0,0.081,z*0.042,1.132,0.086,0.018,trim,25,1)
        s.put(0.498,1.202,z*0.059,0.099,0.338,0.026,CHAR,25,1)
        s.put(0.491,1.266,z*0.073,0.065,0.013,0.009,trim,25)
        s.put(0.486,1.109,z*0.082,0.035,0.035,0.047,trim,25,2,0,PI/2)
        s.put(0.424,1.109,z*0.102,0.164,0.035,0.031,trim,25,1)


def hall_frame(mut s:Set):
    var a=(3*s.theme+7*s.edition)%10
    var b=s.theme
    var wood=s.finish.wood
    var metal=s.finish.metal
    var edge=0.081+0.019*Float32(b%5)
    var cap=2.552+0.076*Float32(b//2)
    var depth=0.115+0.051*Float32(a%3)
    for sign in [-1,1]:
        var t=Float32(sign)
        s.put(t*0.643,1.226,-0.114,0.051,2.449,0.103,EBONY,1)
        s.put(t*(0.665+edge/2),cap/2,-0.134,edge,cap,0.099,wood,19)
        s.put(t*(0.678+edge),cap/2,-0.123,0.028,cap,0.085,metal,2)
        s.put(t*(0.666+edge/2),0.147,-0.156,edge+0.067,0.294,0.129,s.finish.hearth,3,1)
        if b>=5:
            s.put(t*(0.666+edge/2),cap-0.111,-0.154,edge+0.064,0.212,0.148,wood,1,1)
            s.put(t*(0.666+edge/2),cap-0.211,-0.164,edge+0.079,0.024,0.165,metal,2)
    # Fan-shaped or square transom with stepped returns.
    s.put(0,2.727,-0.129,1.346,0.522,0.116,s.finish.paint,1)
    s.put(0,2.472,-0.158,1.451+edge,0.073,0.111,wood,1,1)
    s.put(0,cap+0.044,-0.096-depth/2,1.558+edge,0.082,depth,wood,1,1)
    s.put(0,cap+0.079,-0.102-depth/2,1.614+edge,0.019,depth+0.026,metal,2)
    var parts=3+a%5
    for i in range(parts):
        var x=1.203*((Float32(i)+0.5)/Float32(parts)-0.5)
        var h=Float32(2.982)-cap-0.107 if cap<2.72 else cap-2.521
        var y=Float32(2.981)-h/2 if cap<2.72 else 2.518+h/2
        var width=1.166/Float32(parts)
        if a<5:
            s.put(x,y,-0.19,width-0.022,h-0.009,0.025,wood,1,1)
        else:
            var dx=x*0.29
            s.put(x,y,-0.197,0.036,sqrt(h*h+dx*dx),0.031,metal,2,1,0,0,-atan2(dx,h))
    # Recessed wall lantern. The luminaire and the trim share a centreline.
    var count=1+b%3
    var mid=1.733+Float32(a//5)*0.105
    var pitch=0.656/Float32(count)
    s.put(-0.998,mid,-0.132,0.218,0.743,0.074,metal,2,1)
    for j in range(count):
        var y=mid+(Float32(j)+0.5-Float32(count)/2)*pitch
        s.put(-0.998,y,-0.244,0.142,pitch-0.054,0.142,0xFFEFD2,4,2 if a%2==0 else 1)
        for k in [-1,1]:
            s.put(-0.998,y+Float32(k)*(pitch/2-0.021),-0.23,0.168,0.031,0.19,CHAR,2,1)
    s.light(-0.998,mid,-0.411,0.69,0.546,0.369)


def slider_case(mut s:Set,x:Float32,z:Float32,w:Float32):
    # Head linings above the fabric track, and exterior jambs on the wall
    # returns. They never enter the clear glass opening or the drape stack.
    var a=(s.theme+3*s.edition)%10
    var b=s.edition
    var wood=s.finish.wood
    var metal=s.finish.metal
    var side=1 if x>1 else 0
    var rise=0.144+0.031*Float32(b%5)
    var lip=0.123+0.048*Float32(a//2)+0.041*Float32(side)
    var n=2+a%5
    var span=(w+0.341)/Float32(n)
    var level=2.981-rise
    s.put(x,2.981-rise/2,z-0.233,w+0.392,rise,0.115,s.finish.paint,1)
    s.put(x,level,z-0.191-lip/2,w+0.449,0.039,lip,wood,1,1)
    for i in range(n):
        var u=x+span*(Float32(i)+0.5-Float32(n)/2)
        if a<5:
            s.put(u,level+rise/2,z-0.295,span-0.037,rise-0.058,0.043,wood,19,1)
        else:
            s.put(u,level+rise/2,z-0.309,span-0.026,0.034,0.039,metal,2,1,0,0,atan2((rise-0.065)*Float32(1-2*((i+side)%2)),span))
        if b>=5:
            s.put(u,level+rise/2,z-0.368,0.089,rise+0.016,0.182,wood,1,1)
    for j in [-1,1]:
        var u=x+Float32(j)*(w/2+0.126)
        s.put(u,level/2,z-0.18,0.214,level,0.074,wood,1)
        var sections=1+b//3
        for k in range(sections):
            var length=(level-0.201)/Float32(sections)
            s.put(u,0.117+length*(Float32(k)+0.5),z-0.224,0.169,length-0.075,0.038,s.finish.paint,1,1)
        s.put(u,0.081,z-0.216,0.247,0.162,0.093,s.finish.hearth,3,1)
    if side:
        s.put(x,level+0.041,z-0.287-lip/2,w+0.451,0.019,0.046,metal,2,1)
