"""Charging island between the course and housing lots. Dimensions in metres."""
from std.math import sin, cos, abs
from flint.core.math import Vec3
from flint.assets.model import NativeMesh
from flint.assets.meshlet import weld_positions
from flint.assets.retopo_bake import inspect_mesh_topology
from flint.procedural.part_mating import check_assembly_mating, MatingContract, translate_mesh
from flint.procedural.shapes import box
from estate import Site, turn, rnd, A, PI, INK, IVORY, FIR

comptime FOOT=Float32(0.546)
comptime POST=Float32(0.317)
comptime BAY=Float32(2.81)

def check_arrival() raises:
    var plinth=box(FOOT,0.16,FOOT)
    var post=box(POST,1.48,0.238)
    var stop=box(1.607,0.135,0.193)
    translate_mesh(plinth,Vec3(0,0.08,0))
    translate_mesh(post,Vec3(0,0.9,0))
    translate_mesh(stop,Vec3(BAY/2,0.0675,1.27))
    var parts:List[NativeMesh]=[plinth^,post^,stop^]
    for i in range(len(parts)):
        ref mesh=parts[i]
        var weld=weld_positions(mesh)
        for j in range(len(mesh.indices)):mesh.indices[j]=weld[0][mesh.indices[j]]
        for v in mesh.positions:
            if abs(v)>2.3:raise Error("charger envelope")
        if not inspect_mesh_topology(mesh).watertight:raise Error("open charger part")
    var names:List[String]=["pad","pedestal","stop"]
    var tests:List[MatingContract]=[MatingContract.flush("pad","pedestal",tol=0.004)]
    if not check_assembly_mating(parts,names,tests,require_watertight=True).passed:
        raise Error("charging pedestal joint")

def pedestal(mut s:Site,x:Float32):
    s.put(x,0.08,0,FOOT,0.16,FOOT,0xABAA9D,3)
    s.solid(x,0.9,0,POST,1.48,0.238,0x374A4C,2,3)
    s.put(x,1.39,0,0.412,0.571,0.313,0xE2E4DD,2,3)
    s.put(x,1.68,0,0.42,0.051,0.322,0x0F604E,2,3)
    s.put(x,1.375,0.162,0.304,0.42,0.016,INK,2)
    s.put(x,1.411,0.174,0.244,0.186,0.012,0x85B7B2,29,0,0,0,0,0.4)
    s.put(x,1.258,0.174,0.086,0.042,0.016,0x85E2A7,29,0,0,0,0,0.5)
    for side in [-1,1]:
        var t=Float32(side)
        var u=x+t*BAY/2
        s.put(u,0.072,1.27,1.607,0.135,0.193,0xD2C9AD,3,3)
        for k in [-1,1]:
            s.put(u+Float32(k)*0.493,0.138,1.27,0.172,0.018,0.176,0xE2AF43,2)
        # Inlaid stall marking and a white lightning bolt.
        s.put(u,0.013,4.374,1.09,0.017,1.361,0x286357,0,3)
        for j in range(2):
            var q=Float32(j)-0.5
            s.put(u-0.113*q,0.026,4.374+q*0.447,0.112,0.009,0.565,IVORY,0,0,0.586)
        s.put(u,0.026,4.374,0.386,0.009,0.082,IVORY)
        s.put(x+t*0.248,1.152,0.014,0.107,0.27,0.136,INK,2,3,0,0,t*0.241)
        # Each cable hangs from two separate fittings, above the paving.
        var prev=Vec3(x+t*0.25,1.035,0.018)
        for j in range(1,17):
            var f=Float32(j)/16
            var loop=sin(f*PI)
            var cur=Vec3(x+t*(0.25+0.19*f+0.074*loop),1.035+f*0.402-0.845*loop,0.018+0.17*sin(2*PI*f))
            s.beam(prev.x,prev.y,prev.z,cur.x,cur.y,cur.z,0.031,INK,2,1)
            prev=cur
        s.beam(x+t*0.186,1.437,0.018,prev.x,prev.y,prev.z,0.066,INK,2)
        s.solid(x+t*0.568,0.416,0.583,0.109,0.914,0.109,0xE8B651,2,1)
        s.put(x+t*0.568,0.765,0.583,0.113,0.087,0.113,IVORY,2,1)

def charging_court(mut s:Site):
    # May 2026 Figure 1 registered to the city ortho. Individual stall layout
    # is inferred. Each side of the landscaped median gets two dual ports.
    var p=turn(8.31,33.61,A)
    s.lot(p.x,p.z,17,17,A+PI/2)
    s.origin.y-=0.14
    var home=s.origin
    for side in [-1,1]:
        var a=A+Float32(side)*PI/2
        s.rot=a
        s.origin=home+turn(0,0.619,a)
        for j in range(5):
            s.put(Float32(j-2)*BAY,0.019,3.331,0.102,0.024,5.71,IVORY)
        for sign in [-1,1]:
            pedestal(s,Float32(sign)*BAY)
        s.put(0,0.098,0.392,11.64,0.194,0.174,0xB9AE9B,3,3)
        s.solid(0,1.097,0.071,0.052,2.21,0.057,0x828885,2)
        s.put(0,2.037,0.071,0.937,0.381,0.062,IVORY,2,3)
        s.put(0,2.037,0.109,0.897,0.336,0.016,FIR,9,6,0,0,0,250)
    s.rot=A+PI/2
    s.origin=home
    s.solid(0,0.062,0,11.58,0.238,1.987,0x644C35,3)
    for j in range(58):
        var x=rnd(j+934)*11.21-5.607
        var z=1.48*rnd(j+59)-0.74
        if abs(abs(x)-BAY)<0.76:continue
        var h=0.296+0.372*rnd(j)
        s.put(x,h/2+0.14,z,0.597,h,0.021,IVORY,10,6,rnd(j+357)*PI,0,0,Float32(3+j%3))
    s.view(0,39,-4.984,1.61,7.852,0.459,-0.128)
    s.rot=0
    s.origin=Vec3()
