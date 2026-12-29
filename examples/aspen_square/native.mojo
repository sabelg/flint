"""Geometry inspection in the native Vulkan rig, using a local detail cut around Studio 215."""
from std.math import abs
from std.sys import argv
from flint.core.math import Vec3
from flint.sketch import Stage3D
from flint.procedural.textures import mat_pbr, mat_emissive
from kit import catalog, Set
from suites import schedule
from grounds import views

def vk(p: Vec3) -> Vec3:
    return Vec3(p.x,p.y,-p.z)

def main() raises:
    var args=argv()
    var s=Set()
    schedule(s)
    views(s)
    var meshes=catalog()
    var world=Stage3D("Aspen Square",width=1120,height=700,mood="neon_rain",headless=True)
    var centre=Vec3(-18.45,4.7,15.2)
    for t in s.items:
        if abs(t.p.x-centre.x)>3.08 or abs(t.p.y-centre.y)>1.589 or abs(t.p.z-centre.z)>6.4 or t.mat==27:
            continue
        var color=Vec3(Float32((t.rgb>>16)&255),Float32((t.rgb>>8)&255),Float32(t.rgb&255))*Float32(1.0/255)
        var mat=mat_pbr(color,roughness=0.62,metallic=Float32(0.58 if t.mat==2 else 0.014))
        if t.mat==4 or t.mat==7:
            mat=mat_emissive(color if t.mat==4 else Vec3(1,0.3,0.07),1.8)
        var rot=Vec3(-t.angle.y,-t.angle.x,t.angle.z)*57.29578
        _=world.add(meshes[t.kind],mat,pos=vk(t.p),rot_deg=rot,scale=t.size,cast_shadows=t.mat!=4)
    for j in range(len(s.lights)//2):
        if (s.lights[j*2]-centre).length()<4.85:
            _=world.point_light(vk(s.lights[j*2]),s.lights[j*2+1],intensity=3.1,radius=4.2)
    world.set_exposure(1)
    var eyes: List[Vec3]=[s.views[8],Vec3(-18.34,4.73,11.02),Vec3(-18.082,4.356,14.277)]
    var targets: List[Vec3]=[s.views[9],Vec3(-19.64,4.303,17.48),Vec3(-16.76,4.242,13.52)]
    for k in range(3):
        world.set_camera(vk(eyes[k]),vk(targets[k]),59)
        if not world.capture_shot(String(args[1])+"/native-"+String(k)+".png"):
            raise Error("native capture failed")
        print("Inspector",k,"Vulkan",world.uses_vulkan())
