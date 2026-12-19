"""Fabricated exhaust headers, multi-rib accessory drive and welded engine cradle."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.core.transform import Quat
from flint.procedural.shapes import lathe, tube
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from kinematics import pulley_radius
from parts import Assembly, put

comptime TURN: Float32 = 6.283185307


def exhaust(mut stage: Stage3D, mut parts: Assembly, bank: Int):
    var side = Float32(bank)
    var bright = mat_pbr(Vec3(0.84, 0.86, 0.90), roughness=0.16, metallic=0.94)
    var warm = mat_pbr(Vec3(0.48, 0.38, 0.29), roughness=0.25, metallic=0.82)
    var brushed = mat_pbr(Vec3(0.50, 0.51, 0.53), roughness=0.28, metallic=0.84)
    var collars = MeshBuilder()
    for i in range(6):
        var z = 1.4 - Float32(i)*0.56 + side*0.05
        var col = Float32(i % 3 - 1)
        var group_z: Float32 = 0.27 if i < 3 else -0.45
        var x = 1.72 - 0.065*col
        var path = List[Vec3]()
        path.append(Vec3(side*0.97, 2.34, z))
        path.append(Vec3(side*1.20, 2.30, z-0.02))
        path.append(Vec3(side*(1.49+0.038*col), 2.13, 0.84*z+0.16*group_z))
        path.append(Vec3(side*(x-0.036), 1.87, 0.56*z+0.44*group_z))
        path.append(Vec3(side*x, 1.42, group_z-col*0.15))
        path.append(Vec3(side*(1.68-0.060*col), 0.93, group_z-col*0.13))
        path.append(Vec3(side*(1.64-0.064*col), 0.76, group_z-col*0.11))
        put(stage, parts, tube(path, radius=0.102, segs=32, sides=16), bright, "exhaust", bank)
        collars.add_cylinder(Vec3(side*1.035,2.33,z),Vec3(side*1.11,2.32,z),0.13,0.128,18)
    put(stage, parts, collars^.finish(), warm, "exhaust", bank)

    # Each three-into-one merge has a rolled collar. Downpipes unite aft.
    for group in range(2):
        var z: Float32 = 0.27 if group == 0 else -0.45
        var collector_profile: List[Vec2] = [Vec2(0.164,-0.20),Vec2(0.174,-0.14),
            Vec2(0.226,0.08),Vec2(0.228,0.16),Vec2(0.220,0.19)]
        put(stage, parts, lathe(collector_profile,28), brushed, "exhaust", bank,
            Vec3(side*1.64,0.80,z),Vec3(),Vec3(0.91,1,1.16))
        var path: List[Vec3] = [Vec3(side*1.64,0.66,z),Vec3(side*1.62,0.49,z-0.05),
            Vec3(side*(1.57+Float32(group)*0.15),0.39,z-0.23),
            Vec3(side*(1.53+Float32(group)*0.18),0.39,-0.81),
            Vec3(side*1.62,0.40,-1.21)]
        put(stage, parts, tube(path, radius=0.154, segs=24, sides=16), brushed, "exhaust", bank)
    # Reversed inner wall closes only the annulus, preserving the dark outlet.
    var tip: List[Vec2] = [Vec2(0.16,-0.46),Vec2(0.221,-0.39),Vec2(0.229,-0.32),
        Vec2(0.229,0.28),Vec2(0.246,0.32),Vec2(0.246,0.39),Vec2(0.229,0.415),
        Vec2(0.202,0.409),Vec2(0.198,0.35),Vec2(0.181,-0.32)]
    put(stage, parts, lathe(tip,36), brushed, "exhaust", bank, Vec3(side*1.62,0.40,-1.56),Vec3(-90,0,0))


def ribbed_pulley(radius: Float32) -> NativeMesh:
    var p: List[Vec2] = [Vec2(0.002,-0.084),Vec2(radius*0.93,-0.084),
        Vec2(radius,-0.074)]
    for i in range(5):
        var y: Float32 = -0.071+0.028*Float32(i)
        p.append(Vec2(radius,y))
        p.append(Vec2(radius-0.012,y+0.009))
        p.append(Vec2(radius,y+0.020))
    p.append(Vec2(radius,0.075))
    p.append(Vec2(radius*0.92,0.086))
    p.append(Vec2(radius*0.77,0.086))
    p.append(Vec2(radius*0.70,0.055))
    p.append(Vec2(radius*0.42,0.055))
    p.append(Vec2(radius*0.36,0.092))
    p.append(Vec2(0.002,0.092))
    return lathe(p,40)


def serpentine(wheels: List[Vec3]) -> NativeMesh:
    # Each wheel stores its XY center and radius. Sampling their convex support
    # picks up both the wrapped arcs and straight common external tangents.
    var mesh = MeshBuilder()
    comptime STEPS = 144
    for i in range(STEPS+1):
        var a = Float32(i)*TURN/Float32(STEPS)
        var nx = cos(a)
        var ny = sin(a)
        var support: Float32 = -100
        var w = Vec3()
        for j in range(len(wheels)):
            var v = wheels[j]
            var s = v.x*nx + v.y*ny + v.z
            if s > support:
                support = s
                w = v
        for face in range(4):
            for edge in range(2):
                var corner = (face+edge)%4
                var r = w.z + (Float32(0.025) if corner < 2 else Float32(0.005))
                var z: Float32 = 2.113 if corner == 1 or corner == 2 else 2.030
                var n = Vec3(nx,ny,0)
                if face == 1:
                    n = Vec3(0,0,1)
                elif face == 2:
                    n = Vec3(-nx,-ny,0)
                elif face == 3:
                    n = Vec3(0,0,-1)
                var idx = mesh.add_vertex(Vec3(w.x+nx*r,w.y+ny*r,z),n,Float32(i)/STEPS,Float32(edge))
                if edge == 1 and i > 0:
                    mesh.add_quad(idx-9,idx-8,idx,idx-1)
    return mesh^.finish()


def front_drive(mut stage: Stage3D, mut parts: Assembly):
    var rubber = mat_pbr(Vec3(0.020,0.022,0.024), roughness=0.61)
    var black = mat_pbr(Vec3(0.046,0.054,0.065), roughness=0.25, metallic=0.74)
    var silver = mat_pbr(Vec3(0.58,0.56,0.52), roughness=0.29, metallic=0.76)
    var iron = mat_pbr(Vec3(0.13,0.15,0.16), roughness=0.35, metallic=0.73)
    var wheels: List[Vec3] = [Vec3(0,1.24,pulley_radius(0)), Vec3(-0.84,1.25,pulley_radius(1)),
        Vec3(-0.43,1.83,pulley_radius(2)), Vec3(0,1.99,pulley_radius(3)),
        Vec3(0.54,1.80,pulley_radius(4)), Vec3(0.82,1.22,pulley_radius(5))]
    var mounts = MeshBuilder()
    for i in range(len(wheels)):
        var w = wheels[i]
        put(stage, parts, ribbed_pulley(w.z), black, "drive", 0,Vec3(w.x,w.y,2.075),Vec3(90,0,0))
        # Machine the bolt, spokes and single timing mark around the local shaft axis.
        var face = MeshBuilder()
        face.add_cylinder(Vec3(0,0,0.087),Vec3(0,0,0.121),w.z*0.27,w.z*0.24,6)
        for spoke in range(6):
            var theta = Float32(spoke)*TURN/6
            var orientation = Quat.from_axis_angle(Vec3(0,0,1),theta)
            face.add_beveled_box(Vec3(cos(theta)*w.z*0.55,sin(theta)*w.z*0.55,0.068),
                Vec3(w.z*0.144,w.z*0.036,0.011),0.004,orientation)
        face.add_beveled_box(Vec3(0,w.z*0.855,0.088),Vec3(w.z*0.033,w.z*0.070,0.004),0.002)
        put(stage, parts, face^.finish(), silver, "drive", 0, Vec3(w.x,w.y,2.075), name="Pulley face")
        mounts.add_cylinder(Vec3(w.x,w.y,1.73),Vec3(w.x,w.y,2.013),w.z*0.60,w.z*0.58,18)
    put(stage, parts, mounts^.finish(), iron, "drive")
    put(stage, parts, serpentine(wheels), rubber, "drive")
    # The alternator's circumferential cooling fins sit over a dark recessed core.
    var alt = MeshBuilder()
    var core = MeshBuilder()
    var cx: Float32 = -0.84
    var cy: Float32 = 1.25
    core.add_cylinder(Vec3(cx,cy,1.49),Vec3(cx,cy,1.98),0.205,0.202,36)
    alt.add_cylinder(Vec3(cx,cy,1.47),Vec3(cx,cy,1.53),0.215,0.24,36)
    alt.add_cylinder(Vec3(cx,cy,1.90),Vec3(cx,cy,1.99),0.246,0.219,36)
    for i in range(20):
        var a = Float32(i)*TURN/20
        var offset = Vec3(cos(a)*0.222,sin(a)*0.222,0)
        alt.add_beveled_box(Vec3(cx,cy,1.716)+offset,Vec3(0.024,0.015,0.20),
            0.005,Quat.from_axis_angle(Vec3(0,0,1),a))
    var fasteners = MeshBuilder()
    for i in range(3):
        var a = Float32(i)*TURN/3+0.24
        var x = cx+cos(a)*0.18
        var y = cy+sin(a)*0.18
        fasteners.add_cylinder(Vec3(x,y,1.97),Vec3(x,y,2.008),0.027,0.027,6)
    put(stage, parts, alt^.finish(), silver, "drive")
    put(stage, parts, core^.finish(), black, "drive")
    put(stage, parts, fasteners^.finish(), silver, "drive")


def cradle(mut stage: Stage3D, mut parts: Assembly):
    var steel = mat_pbr(Vec3(0.048,0.056,0.070), roughness=0.33, metallic=0.76)
    var rails = MeshBuilder()
    for bank in range(2):
        var side = Float32(bank*2-1)
        rails.add_beveled_box(Vec3(side*0.88,0.090,0),Vec3(0.060,0.070,1.99),0.012)
        for end in range(2):
            var z = Float32(end*2-1)*1.17
            rails.add_beveled_box(Vec3(side*0.76,0.53,z),Vec3(0.058,0.46,0.059),
                0.012,Quat.from_axis_angle(Vec3(0,0,1),side*0.27))
            rails.add_beveled_box(Vec3(side*0.67,0.95,z),Vec3(0.16,0.044,0.13),0.012)
    for i in range(3):
        rails.add_beveled_box(Vec3(0,0.09,Float32(i-1)*1.93),Vec3(0.88,0.060,0.050),0.009)
    put(stage, parts, rails^.finish(), steel, "stand")


def add_accessories(mut stage: Stage3D, mut parts: Assembly):
    exhaust(stage,parts,-1)
    exhaust(stage,parts,1)
    front_drive(stage,parts)
    cradle(stage,parts)
