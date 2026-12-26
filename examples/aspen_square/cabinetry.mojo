"""Modular cabinet runs, extractor hoods and washstands. All dimensions in metres."""
from kit import Set, PI, CHAR, LINEN, BRONZE, EBONY, INK
from flint.core.math import Vec3


def selection(s:Set,stride:Int,start:Int)->Int:
    # Each shop has its own ordering of the owner's register. Coprime strides
    # pair every one of its ten carcasses with each of its ten door schedules.
    if s.theme<0:
        return 0
    return ((s.theme*10+s.edition)*stride+start)%100


def _knob(mut s:Set,x:Float32,y:Float32,z:Float32,c:Int):
    s.put(x+0.013,y,z,0.025,0.032,0.025,c,2,10,0,0,PI/2)
    s.put(x+0.032,y,z,0.029,0.042,0.042,c,41,3)


def _pull(mut s:Set,x:Float32,y:Float32,z:Float32,c:Int,span:Float32,vertical:Bool):
    for k in [-1,1]:
        var t=Float32(k)*(span/2-0.018)
        s.put(x+0.024,y+t if vertical else y,z if vertical else z+t,0.016,0.053,0.016,c,2,10,0,0,PI/2)
    s.put(x+0.047,y,z,0.019,span,0.019,c,41,2,0,0 if vertical else PI/2)


def _base(mut s:Set,x:Float32,z:Float32,face:Int,metal:Int,model:Int,towel:Bool):
    # The 580 mm module can hold pans, two shallow drawers or a sink base.
    var wood=s.finish.wood
    var panels=3 if model==1 else 2 if model==2 or model==5 else 1
    var h=Float32(0.792)/Float32(panels)
    for j in range(panels):
        var y=0.51+Float32(j)*h+0.5*(h-0.792)
        s.put(x+0.371,y,z,0.035,h-0.009,0.566,face,19 if model==4 else 1,1)
        if model==0 or model==5:
            # A rail-and-stile door, with a recessed field behind its frame.
            for k in [-1,1]:
                var a=Float32(k)
                s.put(x+0.394,y,z+a*0.255,0.015,h-0.011,0.054,wood,1,1)
                s.put(x+0.394,y+(h/2-0.034)*a,z,0.015,0.056,0.455,wood,1,1)
        if towel:
            _pull(s,x+0.386,0.786,z,metal,0.303,False)
        elif model==0 or model==4:
            _knob(s,x+0.388,y+0.253,z+0.192,metal)
        elif model==3:
            _pull(s,x+0.387,y+0.15,z-0.189,metal,0.296,True)
        elif model==1:
            s.put(x+0.401,y+h*0.243,z,0.031,0.029,0.409,metal,41,1)
        else:
            _pull(s,x+0.388,y+h*0.128,z,metal,0.22,False)


def base_run(mut s:Set,x:Float32,z:Float32,finish:Int,brass:Int):
    var code=selection(s,37,14)%10
    # Left to right, three storage bays flank the oven and sink.
    var run:List[Int]=[104,211,325,433,512,141,254,302,420,53]
    var bays=run[code]
    _base(s,x,z-1.16,finish,brass,bays//100,False)
    _base(s,x,z-0.58,finish,brass,(bays//10)%10,False)
    _base(s,x,z+0.58,finish,brass,0 if code%2 else 4,True)
    _base(s,x,z+1.16,finish,brass,bays%10,False)


def cupboard(mut s:Set,x:Float32,mid:Float32,model:Int,finish:Int,brass:Int):
    # Wall unit types 1–5 fill the same opening. Each has its own opening
    # direction, shadow gap, handle placement, cornice and panel construction.
    var wood=s.finish.wood
    var low=Float32(1.667)
    var total=Float32(1.153)
    var width=Float32(1.018)
    s.put(x-0.096,low+total/2,mid,0.432,total,width,wood,1,1)
    s.put(x+0.046,low-0.012,mid,0.071,0.022,width-0.042,0xFFEAD3,4)
    if model==2:
        # Two horizontally hinged panels with finger channels.
        for j in range(2):
            var y=low+total*Float32(2*j+1)*0.25
            s.put(x+0.144,y,mid,0.049,0.563,1.012,finish,1,1)
            s.put(x+0.184,y-0.231,mid,0.032,0.033,0.621,brass,41,1)
    elif model==3:
        # Tambour doors with an exposed rail and continuous bottom grip.
        s.put(x+0.139,2.232,mid,0.044,1.068,1.011,wood,19,1)
        for j in range(9):
            s.put(x+0.165,2.239,mid+(Float32(j)-4)*0.111,0.015,1.067,0.023,finish,1,1)
        s.put(x+0.157,2.791,mid,0.092,0.072,1.022,finish,1,1)
        s.put(x+0.182,1.712,mid,0.068,0.067,1.017,brass,41,1)
    else:
        var wide=model==1
        var rows=3 if model==4 else 2
        var pitch=width/Float32(rows)
        var height=Float32(0.819 if model==5 else 1.141)
        for j in range(rows):
            var v=mid+(Float32(j)+0.5)*pitch-width/2
            var near=Float32(1 if j==0 else -1)
            var y=low+height/2+0.005
            s.put(x+0.136,y,v,0.043,height,pitch-0.01,finish,1,1)
            if wide:
                for side in [-1,1]:
                    var t=Float32(side)
                    s.put(x+0.167,y,v+t*(pitch/2-0.031),0.023,height,0.049,wood,1,1)
                    s.put(x+0.167,y+t*(height/2-0.029),v,0.023,0.055,pitch-0.11,wood,1,1)
                _pull(s,x+0.158,low+0.236,v+near*(pitch/2-0.086),brass,0.265,True)
            elif model==4:
                _knob(s,x+0.157,low+0.112,v,brass)
            else:
                _pull(s,x+0.157,low+0.146,v,brass,0.245,False)
        if model==5:
            s.put(x+0.141,2.666,mid,0.057,0.304,1.009,wood,19,1)
            s.put(x+0.178,2.547,mid,0.034,0.023,0.96,brass,41,1)
    s.put(x-0.049,2.841,mid,0.526,0.048,1.027,wood,1,1)
    if selection(s,37,14)//10==7 and model==5:
        # A shallow hanging rail and three hooks below the transom run.
        s.put(x+0.094,1.561,mid,0.019,0.735,0.019,brass,41,2,0,PI/2)
        for k in [-1,1]:
            s.put(x+0.094,1.615,mid+Float32(k)*0.339,0.021,0.114,0.021,brass,41,2)
        for j in [-1,0,1]:
            s.put(x+0.094,1.538,mid+Float32(j)*0.134,0.059,0.013,0.077,brass,41,12,0,PI/2)


def high_run(s:Set,k:Int)->Int:
    # Each number specifies the two banks straddling the cooking centre.
    # Zero denotes open crockery shelving.
    var banks:List[Int]=[10,3,52,40,1,32,4,25,11,5]
    var pair=banks[selection(s,37,14)//10]
    return pair//10 if k<0 else pair%10


def canopy(mut s:Set,x:Float32,z:Float32):
    var mode=(selection(s,37,14)//10+selection(s,37,14)%10)%5
    var metal=s.finish.metal
    var steel=0xB8B4AD
    var wood=s.finish.wood
    if mode==0 or mode==3:
        # Drawn stainless hood or an oiled brass wrap with vertical straps.
        var body=steel if mode==0 else metal
        s.put(x-0.107,1.967,z,0.574,0.267,0.881,body,41,24)
        s.put(x-0.107,2.551,z,0.237,0.902,0.359,body,41,1)
        if mode==3:
            for i in [-1,1]:
                var a=Float32(i)
                s.rod(Vec3(x+0.179,1.837,z+a*0.318),Vec3(x+0.012,2.103,z+a*0.121),0.021,CHAR,2)
                s.put(x+0.013,2.537,z+a*0.121,0.016,0.878,0.021,CHAR,2,1)
    elif mode==1:
        # Boxed extractor behind a glazed tile niche and a continuous oak lip.
        s.put(x-0.078,2.339,z,0.482,0.969,0.877,s.finish.paint,1,1)
        s.put(x+0.166,2.361,z,0.022,0.798,0.771,wood,19,1)
        for y in [1.914,2.816]:
            s.put(x-0.063,Float32(y),z,0.539,0.092,0.882,wood,1,1)
    elif mode==2:
        # Freestanding cylindrical hood with a deep mesh filter collar.
        s.put(x-0.043,2.43,z,0.447,1.142,0.447,0x434342,41,19)
        for y in [1.891,1.946,2.888]:
            s.put(x-0.043,Float32(y),z,0.458,0.024,0.458,metal,41,19)
    else:
        # Broad plaster breast drawn back to a narrow chimney.
        s.put(x-0.079,2.198,z,0.577,0.675,0.878,LINEN,20,24)
        s.put(x-0.079,2.762,z,0.238,0.474,0.36,LINEN,20,1)
        s.put(x-0.081,1.905,z,0.607,0.093,0.894,wood,1,1)
    s.put(x-0.107,1.828,z,0.594,0.055,0.909,steel,41,1)
    s.put(x-0.044,1.795,z,0.326,0.019,0.673,CHAR,2,1)
    s.put(x+0.195,1.827,z,0.013,0.032,0.247,INK,42,1)
    for k in range(4):
        s.put(x+0.204,1.827,z-0.077+Float32(k)*0.052,0.007,0.011,0.019,LINEN,2,1)
    for j in [-1,1]:
        s.put(x+0.132,1.797,z+Float32(j)*0.297,0.073,0.011,0.073,0xFFF3D5,4,2)


def washstand(mut s:Set,x:Float32,z:Float32,a:Float32,model:Int):
    # x,z is the cabinet centre. Keep the full collision prism even where
    # the carcass is wall hung or has a towel shelf between trestles.
    var wood=s.finish.wood
    var paint=s.finish.paint
    var metal=s.finish.metal
    var open_base=model==4 or model==5 or model==9
    var sill=Float32(0.476 if open_base else 0.214 if model==1 or model==3 else 0.095)
    var height=0.91-sill
    var leaf=x+a*0.263
    s.block(x,z,0.522,1.15,0.92)
    s.put(x,(0.92+sill)/2,z,0.519,0.92-sill,1.151,wood,1,1)
    if open_base:
        s.put(x,0.171,z,0.502,0.048,1.127,wood,1,1)
        for k in [-1,1]:
            var t=Float32(k)
            if model==5:
                for side in [-1,1]:
                    s.put(x+Float32(side)*0.221,0.253,z+t*0.551,0.044,0.451,0.044,metal,41,2)
            else:
                s.put(x,0.254,z+t*0.542,0.499,0.462,0.052,wood,1,1)
        # A pair of folded bath sheets and a basket under the drawer.
        for j in range(3):
            s.put(x,0.232+0.071*Float32(j),z+0.195,0.361,0.073,0.435,LINEN if j!=1 else s.finish.curtain,38,7,0.017*Float32(j-1))
        s.put(x,0.293,z-0.258,0.372,0.201,0.393,0x997451,19,5)
        s.put(x,0.397,z-0.258,0.388,0.032,0.412,0x745638,1,12)
    elif sill<0.19:
        s.put(x,0.064,z,0.441,0.098,1.068,EBONY,1,1)
    var bays=2 if model==2 or model==3 or model==6 or model==7 or model==8 or model==9 else 1
    var pitch=Float32(1.13)/Float32(bays)
    for i in range(bays):
        var v=z+(Float32(i)+0.5)*pitch-0.565
        var split=(model==6 and i==0) or (model==7 and i==1)
        var stack=3 if split or model==1 else 2 if model==0 or model==3 else 1
        var h=height/Float32(stack)
        for j in range(stack):
            var y=sill+(Float32(j)+0.5)*h
            s.put(leaf,y,v,0.042,h-0.011,pitch-0.013,paint if model%3==0 else wood,19 if model==2 or model==8 or model==5 else 1,1)
            if model==7 and not split:
                s.put(leaf+a*0.032,y,v,0.043,0.399,0.021,metal,41,1)
            elif model==0 or model==3 or model==4 or model==6 or model==7:
                s.put(leaf+a*0.031,y+h*0.191,v,0.042,0.022,pitch*0.417,metal,41,1)
            elif model==8 or model==9:
                s.put(leaf+a*0.034,y,v,0.038,h*0.661,0.039,metal,41,1)
            elif model==1 or model==5:
                s.put(leaf+a*0.019,y+h*0.383,v,0.049,0.032,pitch-0.048,metal,41,1)
            else:
                s.put(leaf+a*0.031,y+h*0.339,v+Float32(1 if i==0 else -1)*0.193,0.053,0.047,0.047,metal,2,3)


def _oval(mut s:Set,x:Float32,z:Float32,a:Float32,w:Float32,h:Float32,j:Int):
    # Match the planar reflection shader's X plane on both handed installations.
    var trim=0.044 if j==3 else Float32(0.081)
    s.put(x-0.016*a,1.873,z,h+trim,0.05,w+trim,s.finish.wood if j==5 else s.finish.metal,1 if j==5 else 41,19,0,0,PI/2)
    s.put(x,1.873,z,h,0.054,w,0xA9B4BA,21,19,0,0,PI/2)
    if j==3:
        for k in [-1,1]:
            var u=z+Float32(k)*w*0.357
            s.rod(Vec3(x,2.187,u),Vec3(x-0.012*a,2.636,z),0.022,EBONY,1)
        s.put(x,2.608,z,0.064,0.057,0.064,BRONZE,41,3)


def looking_glass(mut s:Set,x:Float32,z:Float32,a:Float32,model:Int):
    var metal=s.finish.metal
    var wood=s.finish.wood
    var round_frame=model==1 or model==3 or model==5 or model==9
    var sidelights=model==2 or model==5 or model==8 or model==9
    var w=Float32(0.733 if sidelights else 0.979 if round_frame else 1.109)
    var h=Float32(1.129 if model==1 or model==2 else 0.857 if model==6 else 0.733 if model==9 else 0.977 if model==3 else 1.043)
    var y=Float32(1.873)
    if round_frame:
        _oval(s,x,z,a,w,h,model)
    else:
        # Rebated timber, bronze gallery rails, or three hinged faces.
        var timber=model==4 or model==6
        var border=Float32(0.073 if timber else 0.031)
        s.put(x-a*0.013,y,z,0.049,h+border,w+border,wood if timber else metal,1 if timber else 41,1)
        s.put(x,y,z,0.054,h,w,0xA9B4BA,21)
        if model==7:
            for k in [-1,1]:
                s.put(x+a*0.031,y,z+Float32(k)*0.296,0.023,h,0.021,metal,41,1)
        if model==4:
            for k in [-1,1]:
                var v=z+Float32(k)*0.544
                s.put(x+a*0.021,y,v,0.078,h+0.158,0.077,wood,1,1)
                s.put(x+a*0.029,y+Float32(k)*(h/2+0.026),z,0.112,0.042,1.199,wood,1,1)
        if model==6:
            s.put(x+a*0.062,1.39,z,0.179,0.043,1.161,wood,1,1)
    if sidelights:
        for k in [-1,1]:
            var v=z+Float32(k)*0.498
            var face=x+a*0.106
            s.put(x+a*0.015,y,v,0.149,0.203,0.053,metal,41,1)
            if model==2 or model==5:
                s.put(face,y,v,0.081,0.491,0.081,0xFFE8C6,4,2)
                for j in [-1,1]:
                    s.put(face,y+Float32(j)*0.248,v,0.093,0.036,0.093,metal,41,2)
            else:
                s.put(face,y,v,0.031,0.351,0.031,metal,41,2)
                for j in [-1,1]:
                    s.put(face,y+Float32(j)*0.179,v,0.153,0.153,0.153,0xFFEDD5,4,3)
    elif model==3:
        s.put(x+a*0.062,2.681,z,0.171,0.054,0.596,metal,41,1)
        s.put(x+a*0.105,2.648,z,0.058,0.015,0.535,0xFFE1B7,4)
    else:
        s.put(x+a*0.041,y+h/2+0.091,z,0.117,0.061,w,metal,41,1)
        s.put(x+a*0.079,y+h/2+0.078,z,0.057,w*0.927,0.057,0xFFF1DE,4,2,0,PI/2)
