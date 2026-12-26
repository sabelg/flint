"""Model the six-throw crank, side-by-side rods, and twelve ringed pistons."""
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import cylinder, extrude, lathe
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from kinematics import BANK_ANGLE, CRANK_Y, bank, cylinder_z, journal_z, linkage, phasing


def add_mechanism(mut stage: Stage3D):
    var mechanism = stage.group("mechanism")
    var bright = mat_pbr(Vec3(0.74, 0.77, 0.81), roughness=0.28, metallic=0.82)
    var steel = mat_pbr(Vec3(0.34, 0.38, 0.43), roughness=0.27, metallic=0.78)
    var forged = mat_pbr(Vec3(0.20, 0.22, 0.24), roughness=0.43, metallic=0.69)
    var profile: List[Vec2] = [Vec2(0.002, -0.145), Vec2(0.184, -0.145),
                             Vec2(0.201, -0.127), Vec2(0.206, 0.040)]
    for i in range(3):
        var y = Float32(i) * 0.027 + 0.047
        profile.append(Vec2(0.205, y))
        profile.append(Vec2(0.185, y + 0.003))
        profile.append(Vec2(0.185, y + 0.013))
        profile.append(Vec2(0.205, y + 0.015))
    profile.append(Vec2(0.203, 0.135))
    profile.append(Vec2(0.184, 0.146))
    profile.append(Vec2(0.081, 0.146))
    profile.append(Vec2(0.069, 0.136))
    profile.append(Vec2(0.002, 0.136))
    var piston = lathe(profile, segs=36)
    for i in range(12):
        var pose = linkage(i, 0)
        _ = stage.add(piston, bright, pos=Vec3(pose.wrist_x, pose.wrist_y, cylinder_z(i)),
                      rot_deg=Vec3(0, 0, -bank(i) * BANK_ANGLE), parent=mechanism, name="Piston")

    # The rod profile uses both journal centres as manufacturing references.
    var outline: List[Vec2] = [Vec2(-0.115, -0.578), Vec2(0.115, -0.578),
        Vec2(0.135, -0.515), Vec2(0.121, -0.437), Vec2(0.067, -0.366),
        Vec2(0.038, 0.375), Vec2(0.080, 0.454), Vec2(0.081, 0.525),
        Vec2(0.045, 0.575), Vec2(-0.045, 0.575), Vec2(-0.081, 0.525),
        Vec2(-0.080, 0.454), Vec2(-0.038, 0.375), Vec2(-0.067, -0.366),
        Vec2(-0.121, -0.437), Vec2(-0.135, -0.515)]
    var rod = extrude(outline, depth=0.085, bevel=0.012)
    for i in range(12):
        var pose = linkage(i, 0)
        _ = stage.add(rod, steel, pos=Vec3((pose.pin_x + pose.wrist_x) * 0.5,
                          (pose.pin_y + pose.wrist_y) * 0.5, cylinder_z(i)),
                      rot_deg=Vec3(0, 0, pose.rod_deg), parent=mechanism, name="Connecting rod")

    var counter: List[Vec2] = [Vec2(-0.154, 0.345), Vec2(-0.096, 0.406),
        Vec2(0.096, 0.406), Vec2(0.154, 0.345), Vec2(0.144, 0.159),
        Vec2(0.245, -0.112), Vec2(0.237, -0.245), Vec2(0.131, -0.340),
        Vec2(0, -0.365), Vec2(-0.131, -0.340), Vec2(-0.237, -0.245),
        Vec2(-0.245, -0.112), Vec2(-0.144, 0.159)]
    var web = extrude(counter, depth=0.095, bevel=0.02)
    for i in range(12):
        var j = i // 2
        _ = stage.add(web, forged, pos=Vec3(0, CRANK_Y, journal_z(j) + bank(i) * 0.159),
                      rot_deg=Vec3(0, 0, -phasing(j)), parent=mechanism, name="Counterweight")
    var crankpin = cylinder(0.091, 0.091, 0.234, segs=28)
    for j in range(6):
        var pose = linkage(j * 2, 0)
        _ = stage.add(crankpin, bright, pos=Vec3(pose.pin_x, pose.pin_y, journal_z(j)),
                      rot_deg=Vec3(90, 0, 0), parent=mechanism, name="Crankpin")
    var journal = cylinder(0.119, 0.119, 0.165, segs=28)
    for j in range(7):
        _ = stage.add(journal, bright, pos=Vec3(0, CRANK_Y, journal_z(j) + 0.28),
                      rot_deg=Vec3(90, 0, 0), parent=mechanism, name="Main journal")
    var flywheel: List[Vec2] = [Vec2(0.001, -0.065), Vec2(0.27, -0.065), Vec2(0.275, -0.041),
        Vec2(0.40, -0.041), Vec2(0.404, -0.071), Vec2(0.451, -0.071),
        Vec2(0.465, -0.064), Vec2(0.465, 0.063), Vec2(0.451, 0.072), Vec2(0.001, 0.072)]
    _ = stage.add(lathe(flywheel, segs=56), steel, pos=Vec3(0, CRANK_Y, -1.79),
                  rot_deg=Vec3(90, 0, 0), parent=mechanism, name="Flywheel")
