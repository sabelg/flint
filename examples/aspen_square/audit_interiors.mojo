"""Audit the interior kit with a fixed origin, handedness and architectural envelope.

Every comparison uses the sorted multiset of mesh IDs and millimetre extents.
Positions, rotations, material assignments, colours, surface seeds, object order,
suite numbers and artwork indices are excluded. This tests construction variety,
not photographic fidelity. Navigation geometry is checked separately.
"""
from std.math import abs
from flint.core.math import Vec3
from flint.assets.retopo_bake import inspect_mesh_topology
from kit import Set
from cabinetry import washstand, looking_glass, selection
from collection import palette
from joinery import ceiling
from interior import kitchen, bed, bath, fire
from textile import seat_pad, seat_piping, hand_towel, latte_cup, linen_fold


def _mm(value:Float32) raises -> Int:
    if not (value>0 and value<32):
        raise Error("invalid dimensions in interior kit")
    return Int(1000*value+0.5)


def assembly_extents(s:Set,low:Float32=0) raises -> List[Int]:
    var row=List[Int]()
    for part in s.items:
        if part.kind<0 or part.kind>=1024:
            raise Error("invalid mesh kind in interior kit")
        if not (abs(part.p.x)<16 and abs(part.p.z)<16 and part.p.y>=low and part.p.y<=3.1):
            raise Error("interior part outside local bounds")
        var v=part.size
        # Pack the four integers losslessly. Fifteen bits per extent cover
        # the largest ceiling member, and repeated parts retain multiplicity.
        var key=(((part.kind<<15)+_mm(v.x))<<15)+_mm(v.y)
        key=(key<<15)+_mm(v.z)
        var j=len(row)
        row.append(key)
        while j>0 and row[j-1]>key:
            row[j]=row[j-1]
            j-=1
        row[j]=key
    if len(row)==0:
        raise Error("empty interior assembly")
    return row^


def _audit(label:String,family:Int) raises:
    var rows=List[List[Int]]()
    var walls=List[Vec3]()
    var total=0
    for key in range(100):
        var s=Set()
        s.theme=key//10
        s.edition=key%10
        s.finish=palette(s.theme)
        s.rooms.append(Vec3())
        s.rooms.append(Vec3(215,8.35,6.1))
        if family==0:
            kitchen(s,0,0,s.finish.wood)
        elif family==1:
            bed(s,0,0,s.finish.accent,s.finish.wood,1)
        elif family==2:
            bath(s,0,0,1)
        elif family==3:
            fire(s,0,0,1,1.52)
        elif family==4:
            ceiling(s,6.1,8.35)
        else:
            var code=selection(s,61,27)
            washstand(s,-0.661,-0.64,1,code%10)
            looking_glass(s,-0.884,-0.64,1,code//10)
        if key==0:
            walls=s.walls.copy()
        if len(s.walls)!=len(walls):
            raise Error(label+" blocker count changed")
        for j in range(len(walls)):
            if (s.walls[j]-walls[j]).length()>0.0001:
                raise Error(label+" collision envelope changed at "+String(key))
        var row=assembly_extents(s)
        for j in range(len(rows)):
            if rows[j]==row:
                raise Error(label+" repeated construction at "+String(j)+" and "+String(key))
        total+=len(row)
        rows.append(row^)
    print(label,"distinct assemblies",len(rows),"parts",total,"blockers per assembly",len(walls)//2)


def main() raises:
    var meshes=[seat_pad(),seat_piping(),hand_towel(),latte_cup(),linen_fold()]
    for i in range(len(meshes)):
        ref m=meshes[i]
        if i!=2 and i!=4 and not inspect_mesh_topology(m).watertight:
            raise Error("interior shell has an open seam")
        for j in range(len(m.positions)):
            if not (abs(m.positions[j])<=0.625 and abs(m.normals[j])<=1.001):
                raise Error("invalid interior mesh vertex")
    var names:List[String]=["kitchen","bed","bath","hearth","ceiling","vanity"]
    for index in range(len(names)):
        _audit(names[index],index)
