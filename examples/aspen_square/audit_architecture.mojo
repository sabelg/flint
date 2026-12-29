"""Check fixed-width architectural designs with no colour or placement inputs."""
from std.math import abs
from audit_interiors import assembly_extents
from kit import Set
from alpine import _lodge
from village import shopfront
from collection import palette, room_key
from balcony import balcony_detail
from portals import door_leaf, hall_frame, slider_case
from mountain import high_country, SECTORS, BANDS


def compare_designs(label:String,family:Int) raises:
    var records=List[List[Int]]()
    var twin:List[Int]=[110,126,220,314,418]
    var count=100 if family<2 else 105
    for i in range(count):
        var s=Set()
        var key=i if i<100 else room_key(twin[i-100])
        s.theme=key//10
        s.edition=key%10
        s.finish=palette(s.theme)
        var x=Float32(0.0 if i<100 else 3.05)
        if family==0:
            door_leaf(s)
        elif family==1:
            hall_frame(s)
        elif family==2:
            slider_case(s,x,0,4.13)
        else:
            balcony_detail(s,x,0,4.13,False)
        var record=assembly_extents(s,-0.48)
        for j in range(len(records)):
            if records[j]==record:
                raise Error(label+" repeated assembly "+String(j)+" / "+String(i))
        records.append(record^)
    print(label,"distinct assemblies",len(records))


def streets() raises:
    # Discard all placement, colour, foliage, snow and small ornamental parts.
    # A window pattern that is simply reversed still counts as a repeat.
    var records=List[List[Int]]()
    for i in range(40):
        var s=Set()
        if i<26:
            shopfront(s,0,0,Float32(1 if i<13 else -1),i if i<13 else i+4)
        else:
            _lodge(s,0,0,Float32(1 if i<33 else -1),i-19 if i<33 else i+8)
        var row=List[Int]()
        for t in s.items:
            var v=t.size
            if t.mat==33 or t.mat==30 or t.mat==17 or t.mat==11 or v.x*v.y*v.z<=0.03:
                continue
            if min(v.x,min(v.y,v.z))<=0 or max(v.x,max(v.y,v.z))>100:
                raise Error("invalid dimensions on neighboring building")
            var key=(Int(v.x*10+0.5)<<20)+(Int(v.y*10+0.5)<<10)+Int(v.z*10+0.5)
            var k=len(row)
            row.append(key)
            while k>0 and row[k-1]>key:
                row[k]=row[k-1]
                k-=1
            row[k]=key
        if len(row)==0:
            raise Error("empty neighboring building")
        for j in range(i):
            if records[j]==row:
                raise Error("matching building elevations "+String(i)+" / "+String(j))
        records.append(row^)
    print("Distinct neighboring buildings at 10 cm",len(records))


def main() raises:
    streets()
    var m=high_country()
    var bottom=Float32(10000)
    var top=Float32(-10000)
    if m.vertex_count()!=SECTORS*(BANDS+1) or len(m.indices)!=6*SECTORS*BANDS:
        raise Error("incomplete mountain mesh")
    for k in range(m.vertex_count()):
        var y=m.positions[k*3+1]
        if not (abs(y)<2200 and m.normals[k*3+1]>0):
            raise Error("invalid mountain height or normal")
        bottom=min(bottom,y)
        top=max(top,y)
    for k in range(0,len(m.indices),3):
        var a=m.indices[k]*3
        var b=m.indices[k+1]*3
        var c=m.indices[k+2]*3
        ref p=m.positions
        var cross=(p[b+2]-p[a+2])*(p[c]-p[a])-(p[b]-p[a])*(p[c+2]-p[a+2])
        if not cross>0:
            raise Error("degenerate or inverted terrain")
    for j in range(BANDS):
        var last=((j+1)*SECTORS-1)*6
        if m.indices[last+1]!=j*SECTORS or m.indices[last+2]!=(j+1)*SECTORS:
            raise Error("open azimuth seam")
    if top<1600 or bottom>(-200):
        raise Error("incorrect vertical datum")
    print("Terrain vertices",m.vertex_count(),"faces",len(m.indices)//3,"relief",bottom,top)
    var names:List[String]=["door","frame","slider","balcony"]
    for i in range(4):
        compare_designs(names[i],i)
