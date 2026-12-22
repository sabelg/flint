"""Interior millwork and room-scale arrangements in local suite coordinates."""
from std.math import sin, cos
from kit import Set, PI, LINEN, CHAR, EBONY, BRONZE
from interior import art, sofa, warm, table
from atelier import curl_chair, tailored_arm, vessel, shelf_display
from collection import atelier
from cabinetry import selection

def ceiling(mut s:Set,w:Float32,d:Float32):
    # Only the lounge receives the exposed ceiling treatment. The core stays
    # clear of full-height closets, cooking vents and enclosed wet rooms.
    var code=selection(s,43,31)
    var beams=code//10
    var soffit=code%10
    var wood=s.finish.wood
    var trim=s.finish.metal
    var r=w/2
    var length=min(Float32(4.535),d-3.652)
    var mid=d-0.412-length*0.5
    var inner=w-0.281
    # Transverse construction. Levels range from shallow applied mouldings
    # to a banded double girder and a continuous field of narrow cedar fins.
    if beams==0 or beams==6:
        var n=2 if beams==0 else 3
        var bay=length/Float32(n)
        for i in range(n):
            var v=mid-length/2+(Float32(i)+0.5)*bay
            s.put(0,2.977,v,inner,0.046,bay-0.049,wood if beams==6 else s.finish.paint,19 if beams==6 else 20)
            s.put(0,2.955,v+bay/2-0.017,inner,0.091,0.068,wood,1,1)
    elif beams==1 or beams==8:
        var n=6 if beams==1 else 11
        var bay=(length-0.268)/Float32(n-1)
        for i in range(n):
            var v=mid-length/2+0.134+Float32(i)*bay
            s.put(0,2.952,v,inner,0.098 if beams==1 else Float32(0.077),0.063,wood,1,1)
    elif beams==5:
        s.put(0,2.932,mid,inner,0.141,0.277,wood,1,1)
        for k in [-1,1]:
            s.put(0,2.909,mid+Float32(k)*0.153,inner,0.072,0.036,trim,41,1)
            s.put(0,2.944,mid+Float32(k)*1.656,inner,0.113,0.118,wood,1,1)
    else:
        var n=2 if beams==2 or beams==7 else 3 if beams==3 or beams==9 else 4
        var bay=(length-0.482)/Float32(n-1)
        for j in range(n):
            var v=mid-length/2+0.241+Float32(j)*bay
            s.put(0,2.921,v,inner,0.159,0.142,wood,1,1)
            if beams==7:
                s.put(0,2.921,v+0.209,inner,0.159,0.142,wood,1,1)
                for k in [-1,1]:
                    s.put(Float32(k)*(r-0.485),2.842,v+0.104,0.091,0.031,0.379,trim,41,1)
            if beams==9:
                for k in [-1,1]:
                    s.put(Float32(k)*(r-0.634),2.913,v,0.079,0.183,0.154,trim,41,1)
    # Separately fabricated longitudinal runs: window pelmets, coffer
    # rails, lit coves, painted perimeter drops and suspended centre baffles.
    if soffit==0 or soffit==5:
        s.put(0,2.936,mid+length/2,inner,0.132,0.197,wood if soffit==5 else LINEN,1,1)
        if soffit==5:
            s.put(0,2.874,mid+length/2-0.079,inner-0.162,0.029,0.041,0xFFE7C4,4)
        return
    if soffit==8 or soffit==4:
        s.put(0,2.902,mid,0.212,0.198,length,wood,1,1)
        if soffit==8:
            for j in [-1,1]:
                s.put(Float32(j)*0.201,2.917,mid,0.068,0.173,length,wood,1,1)
        return
    for i in [-1,1]:
        var a=Float32(i)
        if soffit==2 or soffit==3 or soffit==7:
            var u=a*(r-0.303)
            s.put(u,2.908,mid,0.367,0.184,length+0.172,wood if soffit==7 else LINEN,1,1)
            if soffit!=3:
                s.put(u+a*0.119,2.813,mid,0.051,0.019,length,0xFFDEA9,4)
        if soffit==1 or soffit==6 or soffit==7 or soffit==9:
            var u=a*r*Float32(0.357 if soffit==7 else 0.541)
            s.put(u,2.902,mid,0.137,0.197,length+0.206,wood,1,1)
            if soffit==6:
                s.put(u-a*0.123,2.894,mid,0.047,0.212,length+0.206,wood,1,1)
            if soffit==9:
                s.put(a*r*0.794,2.923,mid,0.134,0.162,length+0.205,wood,1,1)

def feature(mut s:Set,x:Float32,z:Float32,face:Float32,span:Float32):
    # The front face remains behind the picture frames and upholstered backs.
    var e=s.edition
    var c=s.finish.paint
    var w=s.finish.wood
    var u=x+face*0.012
    if e==0:
        return
    if e==1 or e==5:
        s.put(u,1.48,z,0.021,2.887,span,w if e==1 else c,19)
        for j in range(17):
            s.put(u+face*0.012,1.47,z+span*Float32(j-8)/17,0.009,2.81,0.018,w,1)
    elif e==3 or e==6 or e==8:
        s.put(u,1.477,z,0.022,2.836,span,c,20)
        var panels=3 if e==6 else 2
        for j in range(panels):
            var step=span/Float32(panels)
            var mid=z+(Float32(j)+0.5)*step-span*0.5
            for t in [-1,1]:
                var a=Float32(t)
                s.put(u+face*0.011,1.506,mid+a*(step/2-0.061),0.012,2.53,0.03,c if e!=8 else w,1,1)
                s.put(u+face*0.011,1.506+1.253*a,mid,0.012,0.026,step-0.107,c if e!=8 else w,1,1)
    else:
        var h=Float32(1.163 if e==2 else 1.401)
        s.put(u,h/2,z,0.024,h,span,c if e!=4 else w,19 if e!=7 else 1)
        s.put(u+face*0.009,h,z,0.037,0.051,span,w,1,1)
        if e==7:
            for j in range(6):
                s.put(u+face*0.012,h/2,z+span*Float32(j-3)/6,0.014,h,0.032,w,1)

def gallery(mut s:Set,x:Float32,y:Float32,z:Float32,face:Float32):
    var e=s.edition
    var k=(s.theme*5+e*7+6)%9
    var brief=atelier(s.theme,s.edition)
    if brief.lounge==1 or brief.lounge==3:
        var offset=Float32(1 if (10*s.theme+s.edition)%2==0 else -1)
        shelf_display(s,x,y-0.536,z,face)
        art(s,x,y+0.042,z+offset*0.177,1.102,0.813,k,face)
    elif e==1 or e==8 or e==4:
        var count=3 if e==8 else 2
        for j in range(count):
            var v=(Float32(j)-Float32(count-1)*0.5)*Float32(0.687 if count==3 else 0.952)
            art(s,x,y,z+v,Float32(0.507 if count==3 else 0.766),0.887,k+j*4,face)
    elif e==2 or e==6:
        art(s,x,y,z-0.429,0.943,0.998,k,face)
        for i in [-1,1]:
            art(s,x,y+Float32(i)*0.291,z+0.533,0.639,0.396,k+i+9,face)
    else:
        art(s,x,y,z,Float32(1.839 if e==7 else 1.59),Float32(0.662 if e==9 else 0.831),k,face)
    if e==5 or e==9 or e==3:
        s.put(x+face*0.124,y+0.647,z,0.267,0.044,0.038,s.finish.metal,2,1)
        s.put(x+face*0.241,y+0.634,z,0.097,0.071,0.837,s.finish.metal,2,1)
        s.put(x+face*0.241,y+0.598,z,0.061,0.014,0.789,0xFFE3AD,4)
        warm(s,x+face*0.389,y+0.444,z,0.536)

def seating(mut s:Set,x:Float32,z:Float32,face:Float32,dist:Float32,r:Float32):
    var e=s.edition
    var yaw=face*PI/2
    var c=s.finish.sofa
    var brief=atelier(s.theme,s.edition)
    if brief.lounge==2:
        for i in [-1,1]:
            var f=Float32(i)
            curl_chair(s,x+0.062*face,z+0.689*f,face,f,c)
        s.put(x,0.523,z,0.367,0.044,0.367,s.finish.top,28,2)
        s.put(x,0.248,z,0.11,0.496,0.11,s.finish.metal,2,2)
        s.put(x,0.038,z,0.311,0.049,0.311,s.finish.wood,1,2)
        vessel(s,x,0.545,z,0.781,s.theme*10+s.edition)
        s.block(x,z,0.341,0.345)
    else:
        sofa(s,x,z,yaw,c,s.finish.accent)
        if brief.lounge!=5:
            tailored_arm(s,x,z,face)
    table(s,x+face*dist,z+Float32(-0.193 if e==6 else 0.123 if e==4 else -0.033),r,0.414)

def finish_room(mut s:Set,first:Int):
    # Only furniture built in this unit is touched. Hallway signs and door controls
    # retain their shared appearance and collision identifiers.
    var p=s.finish
    for i in range(first,len(s.items)):
        ref item=s.items[i]
        if item.mat==9:
            item.arg=Float32(1+(p.rug+s.edition*2)%9)
            item.rgb=0xE2D9CF
        if item.mat==2 and item.rgb==BRONZE:
            item.rgb=p.metal
        if item.mat==5 and item.kind==9 and item.size.z>0.3:
            item.rgb=p.curtain
        if item.mat==8 and item.size.x>0.35:
            item.arg=Float32((Int(item.arg)+s.theme*2+s.edition)%9)
        if item.mat==12 and item.size.y>0.6:
            item.rgb=p.tile
        if item.mat==20 and item.size.y>0.5 and item.rgb==0xE4D8C6:
            item.rgb=p.wall
        if item.mat==19 and item.rgb==0x464954:
            item.rgb=p.wood if s.edition%3==0 else 0x454342
