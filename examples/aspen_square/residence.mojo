"""Suite planning in metres. The hallway is local z=0, and glazing is at positive z."""
from kit import Set, PI, PLASTER, LINEN, EBONY, CHAR
from flint.core.math import Vec3
from interior import warm, art, bed, bath

def cooper_plan(n:Int) -> Int:
    # Rows fix the service core. Columns specify the hearth, sleeping alcove
    # and privacy return. The register is independent of the finishes.
    var keys:List[Int]=[
        215,318,419,218,321,422,223,324,201,302,403,
        204,305,406,207,308,409,210,311,412,213,316,
        415,216,319,420,221,322,423,224,401,202,303,
        404,205,306,407,208,309,410,211,312,413,214,
        317,416,217,320,421,222,323,424,301,402,203,
        304,405,206,307,408,209,310,411,212,315,414]
    for j in range(len(keys)):
        if keys[j]==n:
            return j
    return -1


def wet_room(mut s:Set,x:Float32,z:Float32,a:Float32,reverse:Bool):
    # Reverse the *entire* installation including opening, vanity, shower and taps.
    var saved=s.offset
    if reverse:
        s.offset=s.pt(0,0,2*z)
        s.side=-s.side
    bath(s,x,z,a)
    if reverse:
        s.side=-s.side
        s.offset=saved


def return_wall(mut s:Set,x:Float32,z:Float32,w:Float32,d:Float32,openwork:Bool=False):
    # Clad jambs and a shadow line around a full-height plaster or timber return.
    var horiz=w>d
    var width=max(w,d)
    var wall=s.finish.wood
    if openwork:
        s.block(x,z,w,d,3)
        for k in range(Int(width/0.101)+1):
            var v=(Float32(k)/Float32(Int(width/0.101))-0.5)*(width-0.054)
            s.put(x+v if horiz else x,1.49,z if horiz else z+v,0.042 if horiz else w,2.955,d if horiz else 0.042,wall,19,1)
        for y in [0.061,2.916]:
            s.put(x,Float32(y),z,w+0.014,0.12,d+0.014,wall,1,1)
        return
    s.solid(x,1.5,z,w,3,d,s.finish.wall,20)
    for a in [-1,1]:
        var v=Float32(a)*(width/2-0.019)
        s.put(x+v if horiz else x,1.491,z if horiz else z+v,0.041 if horiz else w+0.019,2.979,d+0.019 if horiz else 0.041,wall,1,1)
    s.put(x,0.074,z,w+0.035,0.148,d+0.035,wall,1,1)
    s.put(x,2.887,z,w+0.027,0.154,d+0.027,wall,1,1)


def cloak(mut s:Set,x:Float32,z:Float32,width:Float32,depth:Float32,face:Float32):
    # Full-height fitted coat cupboard, boots below, ventilated oak doors above.
    var metal=s.finish.metal
    var wood=s.finish.wood
    s.solid(x,1.5,z,width,3,depth,wood,19)
    var edge=x+face*width/2
    var leaves=max(1,Int(depth/0.47))
    for j in range(leaves):
        var panel=depth/Float32(leaves)
        var v=z+panel*(Float32(j)+0.5)-depth/2
        s.put(edge+face*0.013,1.316,v,0.034,2.421,panel-0.01,s.finish.paint,19,1)
        s.put(edge+face*0.017,2.732,v,0.035,0.381,panel-0.01,wood,19,1)
        s.put(edge+face*0.059,1.124,v+panel*0.312,0.046,0.367,0.021,metal,2,1)
        for k in range(3):
            s.put(edge+face*0.032,0.302+Float32(k)*0.048,v,0.009,0.016,0.671*panel,EBONY,1,1)
    s.put(edge+face*0.021,0.089,z,0.047,0.069,depth,EBONY,1,1)


def studio_core(mut s:Set,n:Int,core:Int,arrangement:Int) -> Float32:
    # A compact wet block or a recessed one beyond the mudroom. In the
    # last pair the cook has a separate butler's pantry off the entry.
    var depth=Float32(0 if core<2 else 0.53 if core<4 else 0.24)
    var centre=Float32(1.796)
    wet_room(s,centre,1.582+depth,-1,core%2==1)
    if core==2 or core==3:
        cloak(s,1.828,0.409,2.127,0.611,-1)
    elif core>=4:
        return_wall(s,1.847,0.265,2.181,0.341)
        cloak(s,-1.643,0.586,0.941,0.941,1)
        return_wall(s,-1.691,1.113,1.027,0.108)
    if core==1 or core==3:
        return_wall(s,-1.011,2.67,0.114,1.248,core==3)
    elif core==5:
        return_wall(s,-1.612,3.398,1.088,0.116)
    var back=2.981+depth
    s.put(centre,1.489,back,2.018,2.977,0.021,s.finish.wall,20)
    s.put(centre,0.611,back+0.021,2.018,1.217,0.029,s.finish.wood,19)
    s.put(centre,1.222,back+0.03,2.026,0.037,0.054,s.finish.metal,2,1)
    if arrangement==8 or arrangement==9:
        return_wall(s,1.383,back+0.114,3.06,0.126)
    elif s.edition%3==0:
        art(s,centre,1.997,back+0.048,1.151,0.838,n+7)
    else:
        for j in [-1,1]:
            art(s,centre+0.381*Float32(j),1.978,back+0.048,0.546,0.81,n+j)
    return back


def cross_bed(mut s:Set,z:Float32,cloth:Int,wood:Int):
    # Rotate the whole assembly about the bed, including lamps and the
    # collision footprints. Pillows look towards the picture window.
    var x=Float32(1.383)
    var pivot=s.pt(x,0,z)
    var items=len(s.items);var lights=len(s.lights);var walls=len(s.walls)
    bed(s,x,z,cloth,wood,1)
    var sign=s.side
    for j in range(items,len(s.items)):
        ref it=s.items[j]
        var d=it.p-pivot
        it.p=pivot+Vec3(-sign*d.z,d.y,sign*d.x)
        it.angle.x-=sign*PI/2
    for j in range(lights,len(s.lights),2):
        var d=s.lights[j]-pivot
        s.lights[j]=pivot+Vec3(-sign*d.z,d.y,sign*d.x)
    for j in range(walls,len(s.walls),2):
        var d=s.walls[j]-pivot
        var size=s.walls[j+1]
        s.walls[j]=pivot+Vec3(-sign*d.z,d.y,sign*d.x)
        s.walls[j+1]=Vec3(size.z,size.y,size.x)
    s.beds[len(s.beds)-1]=Vec3(0,s.beds[len(s.beds)-1].y,sign)


def durant_plan(n:Int)->Int:
    # One plan per pair of bedroom treatments; the two digits specify
    # the west and east sides of the hall, respectively.
    var ids:List[Int]=[102,103,104,105,106,107,114,115,116,117,118,119,
                       120,121,122,127,128,129,130,131,132,133,134,135]
    var plan:List[Int]=[12,35,24,15,2,46,14,3,23,56,1,0,
                        34,25,6,13,36,5,26,4,11,22,45,16]
    for k in range(len(ids)):
        if ids[k]==n:
            return plan[k]
    return 0


def suite_hall(mut s:Set,r:Float32,a:Float32,style:Int):
    # Preserve the plumbing spine. The approach to a bedroom can be from
    # the entry, from the middle landing or through a dressing bay.
    var split=Float32(0.721)
    var x=split*a
    var end=Float32(4.117)
    if style==1 or style==5:
        return_wall(s,x,2.833,0.135,2.569)
        if style==5:
            cloak(s,a*1.051,2.983,0.495,1.839,-a)
            return_wall(s,1.016*a,1.532,0.688,0.137)
    elif style==2 or style==4:
        return_wall(s,x,0.646,0.131,1.218)
        return_wall(s,x,3.387,0.131,1.468,style==4)
        if style==4 and r>3.5:
            return_wall(s,1.019*a,2.713,0.674,0.113)
    elif style==3 or style==6:
        return_wall(s,x,1.398,0.127,2.738)
        if style==3:
            cloak(s,1.046*a,1.778,0.479,1.786,-a)
        else:
            return_wall(s,a*0.543,2.714,0.467,0.114)
            return_wall(s,a*0.342,2.134,0.113,1.106,True)
    else:
        return_wall(s,x,1.21,0.124,2.359)
    return_wall(s,a*(r+0.7)*0.5,end,r-0.7,0.116)
    var jamb=Float32(0.811 if style==1 or style==5 else 1.956 if style==2 or style==4 else 3.396 if style!=0 else 3.23)
    var span=Float32(1.48 if style==1 or style==5 else 1.435 if style==2 or style==4 else 1.304 if style!=0 else 1.643)
    s.put(x,2.718,jamb,0.134,0.564,span,s.finish.wall,20)
    s.put(x,2.436,jamb,0.185,0.089,span+0.146,s.finish.wood,1,1)
    for j in [-1,1]:
        s.put(x,1.224,jamb+Float32(j)*(span/2-0.023),0.175,2.444,0.062,s.finish.wood,1,1)
    s.put(x,0.016,jamb,0.176,0.032,span,s.finish.metal,2)
    if style==2 or style==6:
        return_wall(s,a*1.187,4.343,0.11,0.438)
    wet_room(s,a*(r-1.22),5.713,-a,style==2 or style==3 or style==5)


def short_hall(mut s:Set,n:Int):
    # The narrow courtyard suites have a reading arch, end passage,
    # staggered entry or a central pocket opening.
    if n==101:
        return_wall(s,0.55,5.599,0.115,4.73)
    elif n==112:
        return_wall(s,0.55,4.912,0.136,3.373)
        return_wall(s,1.362,3.288,1.748,0.13)
        return_wall(s,0.55,7.921,0.136,0.243)
        s.put(0.55,2.699,7.192,0.125,0.602,1.21,s.finish.wood,1)
    elif n==124:
        return_wall(s,0.55,5.217,0.148,3.502)
        return_wall(s,1.264,6.907,1.461,0.112,True)
        cloak(s,0.893,0.732,0.482,1.143,-1)
    else:
        return_wall(s,0.55,3.986,0.136,1.534)
        return_wall(s,0.55,6.997,0.136,2.067)
        s.put(0.55,2.653,5.356,0.144,0.694,1.213,s.finish.wall,20)
        s.put(0.55,2.306,5.356,0.186,0.084,1.271,s.finish.wood,1,1)
