"""Native Vulkan inspection keyframes, sharing the exact mesh library and instance set."""
from std.sys import argv
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr, mat_emissive
from stage import catalog
from apartment import furnish
from rain_layout import Layout


def vk(p: Vec3) -> Vec3:
    # The Stage3D Vulkan rig looks down +Z. Mirror the entire set, including rotations.
    return Vec3(p.x,p.y,-p.z)


def main() raises:
    var args = argv()
    var layout = Layout(String(args[1]))
    var s = furnish(layout)
    var meshes = catalog()
    var world = Stage3D("Rain Room",width=1152,height=686,mood="neon_rain",headless=True)
    for t in s.items:
        var color = Vec3(Float32((t.rgb>>16)&255),Float32((t.rgb>>8)&255),Float32(t.rgb&255))*Float32(1.0/255)
        var mat = mat_pbr(color,roughness=0.54,metallic=Float32(0.68 if t.mat==2 or t.mat==36 or t.mat==37 else 0.01))
        if t.mat==4 or t.mat==5 or t.mat==9 or t.mat==35 or t.mat==27:
            mat=mat_emissive(color,Float32(0.72 if t.mat==9 or t.mat==35 else 2.1))
        var rot=Vec3(-t.angle.y,-t.angle.x,t.angle.z)*57.29578
        _=world.add(meshes[t.kind],mat,pos=vk(t.p),rot_deg=rot,scale=t.size,cast_shadows=t.mat!=5 and t.mat!=4)
    for j in range(len(s.lights)//2):
        _=world.point_light(vk(s.lights[j*2]),s.lights[j*2+1],intensity=4.0,radius=4.2)
    _=world.point_light(Vec3(-1.38,1.97,3.27),Vec3(0.15,0.58,0.69),intensity=6,radius=5)
    world.set_exposure(1)
    for k in range(3):
        world.set_camera(vk(s.views[k*2]),vk(s.views[k*2+1]),54)
        if not world.capture_shot(String(args[2])+"/native-"+String(k)+".png"):
            raise Error("could not capture the native viewport")
        print("native keyframe",k,"Vulkan",world.uses_vulkan())
