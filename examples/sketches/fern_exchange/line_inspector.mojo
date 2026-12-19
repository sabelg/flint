"""Reversible inspection trolley with sprung axle boxes and an optical rangefinder."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from workshop_finish import service_enamel
from flint.core.math import Vec3, Quat
from flint.procedural.textures import mat_pbr, mat_emissive
from flint.sketch import Stage3D
from craft import PI, block, rod
from machines import casing, cylinder, rail, oval, CREAM, GRAPHITE, PETROL, RUBBER, STEEL, COPPER

def inspection_trolley(mut stage:Stage3D) raises:
    var paint=MeshBuilder()
    var turret=MeshBuilder()
    var lamps=MeshBuilder()
    var pos=Vec3(3.86,0,-20.60)
    casing(paint,0,.42,0,.94,.23,1.16,.13,.035,GRAPHITE)
    casing(paint,0,.59,0,.99,.17,1.17,.12,.022,PETROL)
    casing(paint,0,.74,-.04,.96,.26,1.06,.13,.044,CREAM)
    casing(paint,0,.88,-.12,.85,.055,.72,.095,.013,0xffdfd7be)
    # Raised glass optics protected by two bronze hoops, with an articulated stem.
    cylinder(paint,Vec3(0,.85,.16),Vec3(0,1.02,.16),.17,GRAPHITE)
    # The stereo head turns on a geared yaw bearing. All optical parts share
    # that local pivot, including the collars and the recessed glass fronts.
    cylinder(turret,Vec3(0,-.07,0),Vec3(0,.03,0),.19,STEEL)
    casing(turret,0,.10,.015,.67,.245,.39,.076,.032,CREAM)
    casing(turret,0,.09,.209,.54,.145,.047,.048,.009,RUBBER)
    for j in range(2):
        var s=Float32(2*j-1)
        var lens=Vec3(s*.17,.105,.224)
        cylinder(turret,lens,lens+Vec3(0,0,.052),.068,STEEL)
        cylinder(turret,lens+Vec3(0,0,.052),lens+Vec3(0,0,.057),.055,PETROL)
        cylinder(lamps,lens+Vec3(0,0,.059),lens+Vec3(0,0,.066),.033,0xffb6e5de)
        for ring in range(4):
            var joint=Vec3(s*.454,.487+Float32(ring)*.034,-.19)
            cylinder(paint,joint,joint+Vec3(0,.013,0),.064,STEEL,12)
        # On each flank a protective rub strip stands proud of the access hatch.
        casing(paint,s*.471,.73,-.034,.027,.122,.78,.012,.006,GRAPHITE)
        for bolt in range(3):
            var stud=Vec3(s*.488,.731,Float32(bolt-1)*.27)
            cylinder(paint,stud,stud+Vec3(s*.012,0,0),.019,STEEL,6)
        var low=Vec3(s*.39,.79,.31)
        rail(paint,low,low+Vec3(s*.04,.27,.02),low+Vec3(0,.29,-.21),.024,COPPER)
        for axle in range(2):
            var z=Float32(2*axle-1)*.41
            rod(paint,Vec3(s*.34,.52,z*.68),Vec3(s*.49,.198,z),.068,GRAPHITE)
            cylinder(paint,Vec3(s*.46,.198,z),Vec3(s*.58,.198,z),.087,STEEL)
            casing(paint,s*.52,.389,z,.24,.081,.47,.071,.024,PETROL)
            block(paint,s*.52,.43,z,.075,.007,.22,0xffe1ac62)
        for j in range(6):
            block(paint,s*.479,.744,-.36+Float32(j)*.07,.016,.10,.028,GRAPHITE)
        for j in range(3):
            oval(paint,s*.395,.912,-.36+Float32(j)*.18,.017,.008,.017,STEEL)
    for j in range(6):
        block(paint,Float32(j-3)*.085,.918,-.27,.043,.017,.265,GRAPHITE)
    rail(paint,Vec3(-.32,.80,-.5),Vec3(-.21,.67,-.77),Vec3(.16,.59,-.5),.028,COPPER)
    _=stage.add(paint^.finish(),service_enamel(stage,Vec3(.97,.95,.90)),pos=pos,name="Line inspector")
    var pivot=pos+Vec3(0,.982,.16)
    _=stage.add(turret^.finish(),mat_pbr(Vec3(.96,.94,.85),roughness=.37,metallic=.43),pos=pivot,name="Inspector optical turret")
    _=stage.add(lamps^.finish(),mat_emissive(Vec3(.75,.93,.87),2.0),pos=pivot,cast_shadows=False,name="Inspector rangefinder")
    for axle in range(2):
        var wheels=MeshBuilder()
        for side in range(2):
            var s=Float32(2*side-1)
            cylinder(wheels,Vec3(s*.445,0,0),Vec3(s*.62,0,0),.192,RUBBER,28)
            cylinder(wheels,Vec3(s*.622,0,0),Vec3(s*.636,0,0),.128,PETROL,28)
            cylinder(wheels,Vec3(s*.636,0,0),Vec3(s*.652,0,0),.058,STEEL)
            for j in range(18):
                var angle=Float32(j)*PI/9
                var p=Vec3(s*.533,.190*cos(angle),.190*sin(angle))
                wheels.add_beveled_box(p,Vec3(.078,.008,.016),bevel=.004,rot=Quat.from_axis_angle(Vec3(1,0,0),angle),color=GRAPHITE)
                if j%3==0:
                    oval(wheels,s*.64,.097*cos(angle),.097*sin(angle),.009,.011,.011,STEEL)
        _=stage.add(wheels^.finish(),mat_pbr(Vec3(.9,.9,.87),roughness=.57,metallic=.20),pos=pos+Vec3(0,.198,Float32(2*axle-1)*.41),name="Inspector wheelset")
