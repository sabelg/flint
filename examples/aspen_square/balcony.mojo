"""Exterior millwork. Local +Z faces out from the suite's sliding doors.

All pieces attach to the permanent slab, guard or opaque side returns. The
threshold, upper sight line and existing collision envelope remain unchanged.
"""
from std.math import atan2, sqrt
from kit import Set, CHAR



def _brace(mut s:Set,x:Float32,z:Float32,w:Float32,h:Float32,t:Float32,col:Int):
    s.put(x,0.379,z,sqrt(w*w+h*h),t,0.042,col,1,0,0,0,atan2(h,w))


def _guard(mut s:Set,x:Float32,z:Float32,w:Float32,series:Int,edition:Int):
    # Six infill sections in the steel channels. A tighter post spacing on
    # the wide decks keeps the same physical proportions between buildings.
    var wood=s.finish.wood
    var bronze=s.finish.metal
    var panel=series%6
    var bays=(4 if w>4.81 else 3)+(edition%2)
    var run=(w-0.437)/Float32(bays)
    var size=0.052+Float32(edition//2)*0.006
    for i in range(bays):
        var u=x+run*(Float32(i)-(Float32(bays)-1)/2)
        if i!=0:
            s.put(u-run/2,0.381,z+1.895,0.074,0.45,0.069,wood,1)
        if panel==0:
            # Crossbuck with the two members in different planes.
            _brace(s,u,z+1.885,run-0.056,0.436,size,wood)
            _brace(s,u,z+1.929,run-0.056,-0.436,size,wood)
        elif panel==1:
            # V-jointed wainscot, capped with narrow metal battens.
            s.put(u,0.379,z+1.877,run-0.087,0.411,0.028,wood,19)
            for j in [-1,1]:
                s.put(u+Float32(j)*run*0.37,0.38,z+1.901,0.031,0.417,0.023,bronze,2)
        elif panel==2:
            # Alternating chevrons. Continue the diagonal over the next bay.
            var side=Float32(1 if (i+edition)%2==0 else -1)
            _brace(s,u,z+1.89,run-0.035,0.431*side,size+0.023,wood)
            s.put(u,0.379,z+1.921,0.097,0.112,0.026,bronze,2)
        elif panel==3:
            # Recessed tongue and groove field with a floating center panel.
            s.put(u,0.38,z+1.879,run-0.122,0.352,0.03,wood,1)
            s.put(u,0.38,z+1.904,run-0.213,0.263,0.024,0x393938,2)
            s.put(u,0.38,z+1.919,run-0.264,0.218,0.021,s.finish.paint,19)
        elif panel==4:
            # Paired uprights catch light against the charcoal skirting.
            for j in [-1,1]:
                s.put(u+Float32(j)*run*0.114,0.379,z+1.892,size+0.022,0.429,0.06,wood,1)
        else:
            s.put(u,0.383,z+1.886,run-0.108,0.42,0.048,s.finish.paint,19)
            s.put(u,0.381,z+1.922,run-0.067,size,0.032,wood,1)
    if series>=6:
        # Continuous brass weather strip or two inset channel profiles.
        s.put(x,0.172,z+1.918,w-0.356,0.024,0.021,bronze,2)
        if series%2:
            s.put(x,0.59,z+1.918,w-0.356,0.019,0.019,bronze,2)


def _surround(mut s:Set,x:Float32,z:Float32,w:Float32,series:Int,edition:Int):
    # The 23 cm end returns fit between the door frames and brick shafts.
    # Their profile and level are keyed independently of the guard style.
    var wood=s.finish.wood
    var metal=s.finish.metal
    var r=w/2
    var height=2.508+Float32(edition%4)*0.026
    var projection=0.257+Float32(edition//2)*0.048
    var drop=0.079+Float32(series%3)*0.024
    var profile=edition%5
    s.put(x,2.58,z+0.133,w+0.402,0.171,0.117,wood,1)
    s.put(x,2.682,z+projection*0.5,w+0.477,0.073,projection,CHAR,2)
    s.put(x,2.624,z+projection-0.014,w+0.471,0.061,0.04,metal,2)
    for j in [-1,1]:
        var a=Float32(j)
        var u=x+a*(r+0.116)
        var v=z+0.171
        s.put(u,height/2,v,0.188,height,0.116,wood,1)
        s.put(u,height-0.085,v+0.032,0.235,0.168,0.198,0x463C34,1)
        s.put(u,0.318,v+0.034,0.238,0.629,0.192,0x88725F,3)
        s.put(u,0.649,v+0.045,0.262,0.076,0.214,0xA48E77,28)
        if profile==0 or (profile==1 and j==1) or (profile==2 and j<0):
            var length=0.471+0.094*Float32(series%3)
            var rise=0.396+0.025*Float32(edition%3)
            s.put(u,2.508,z+0.184+length/2,0.149,drop,length+0.224,wood,1)
            s.put(u,2.47-rise/2,z+0.213+length/2,0.102,sqrt(length*length+rise*rise),0.095,wood,1,0,0,atan2(length,rise))
        elif profile==3:
            s.put(u,1.544,z+0.242,0.211,1.682,0.071,s.finish.paint,19)
            for k in range(3):
                s.put(u,0.843+Float32(k)*0.731,z+0.285,0.217,0.069,0.023,metal,2)
        else:
            s.put(u,1.508,z+0.241,0.067,1.674,0.039,metal,2)
    if edition>=5:
        for i in range(5):
            var u=x+Float32(i-2)*(w-0.335)/4
            s.put(u,2.518,z+projection*0.623,0.084,0.158,projection*0.887,wood,1)


def balcony_detail(mut s:Set,x:Float32,z:Float32,w:Float32,ground:Bool):
    var key=10*s.theme+s.edition
    # Two-bay suites use complementary rails on their paired decks.
    var series=(s.theme+5*(1 if x>1 else 0))%10
    var edition=(s.edition+3*(1 if x>1 else 0))%10
    _guard(s,x,z,w,series,edition)
    _surround(s,x,z,w,series,edition)
    var r=w/2
    var wood=s.finish.wood
    var metal=s.finish.metal
    # Rebated oak cap on the inside of the standing steel rail. Winter snow
    # remains on the metal cap directly above the interior finger pull.
    s.put(x,0.994,z+1.737,w-0.058,0.054,0.028,wood,1)
    s.put(x,0.134,z+1.883,w-0.147,0.073,0.041,wood,1)
    s.put(x,0.624,z+1.883,w-0.147,0.068,0.041,wood,1)
    for j in [-1,1]:
        var u=x+Float32(j)*(r-0.169)
        # Short colonnette and a return over the end of the wall siding.
        s.put(u,0.375,z+1.894,0.135,0.577,0.064,wood,1)
        s.put(u,0.833,z+1.869,0.112,0.059,0.108,metal,2)
        s.put(u,0.958,z+1.869,0.119,0.041,0.126,wood,1)
    if x>1:
        # A continuous lapped teak return marks the secondary deck on the
        # five double-bay suites. Carry its front rail around both corners.
        for j in [-1,1]:
            var u=x+Float32(j)*(r+0.059)
            s.put(u,0.616,z+0.961,0.034,0.095,1.721,wood,1)
            s.put(u,0.137,z+0.961,0.034,0.079,1.721,wood,1)
            s.put(u,0.374,z+0.541,0.036,0.462,0.085,wood,1)
            s.put(u,0.374,z+1.464,0.036,0.462,0.085,wood,1)
    if not ground:
        var count=4+2*(key%3)
        for i in range(count):
            var t=(Float32(i)+0.5)/Float32(count)-0.5
            s.put(x+t*(w-0.52),-0.278,z+0.967,0.073,0.058,1.656,wood,1)
        s.put(x,-0.23,z+1.905,w-0.136,0.097,0.117,wood,1)
        for j in [-1,1]:
            var u=x+Float32(j)*(r-0.168)
            var depth=0.737+Float32(edition)*0.035
            s.put(u,-0.328,z+0.214+depth/2,0.176,0.15,depth+0.237,wood,1)
            s.put(u,-0.414,z+0.3,0.167,0.101,0.431,CHAR,2)
