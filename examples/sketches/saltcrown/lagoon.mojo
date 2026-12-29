"""Shallow solar saltern and its lee-side anchorage. The bed occludes reflections at shore."""
from std.math import cos, max, min, pow, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_BLEND, MAT_FLAG_DOUBLE_SIDED
from flint.render.stage_material import StageMaterial
from flint.sketch import Stage3D
from city import TAU, box

comptime ART = "examples/sketches/saltcrown/"
comptime TIDE = Float32(-.20)
comptime SEGMENTS = 160

def reflection(mut stage:Stage3D,mesh:NativeMesh,material:StageMaterial,
               pos:Vec3=Vec3(),name:String="Harbour reflection") -> Int:
    var echo=material.copy()
    echo.asset.flags |= MAT_FLAG_DOUBLE_SIDED
    echo.asset.base_color=echo.asset.base_color*.66
    # Ambient light keeps downward-facing mirrored roofs legible in the water.
    echo.asset.emissive=echo.asset.emissive*.55+Vec3(.12,.16,.19)
    return stage.add(mesh,echo,pos=Vec3(pos.x,2*TIDE-pos.y,pos.z),
                     scale=Vec3(1,-1,1),cast_shadows=False,name=name)

def waterfront(mut stage:Stage3D,mesh:NativeMesh,material:StageMaterial,
               name:String,cast_shadows:Bool=True):
    _=stage.add(mesh,material,name=name,cast_shadows=cast_shadows)
    _=reflection(stage,mesh,material)

def rim(angle:Float32) -> Vec3:
    # Soft rectangular tidal basin with coves at the salt creeks.
    var c=cos(angle)
    var s=sin(angle)
    var r=1/pow((c*c)*(c*c)+(s*s)*(s*s),Float32(.25))
    var shelf=1+.018*sin(angle*7)+.013*cos(angle*11)+.009*sin(angle*23)
    return Vec3(c*r*104*shelf,0,s*r*82*shelf+3)

def ring(mut m:MeshBuilder,inner:Float32,outer:Float32,y0:Float32,y1:Float32,
         c0:UInt32,c1:UInt32,uvscale:Float32):
    var start=m.mesh.vertex_count()
    for i in range(SEGMENTS+1):
        var angle=Float32(i)*TAU/Float32(SEGMENTS)
        var shore=rim(angle)
        for row in range(2):
            var radius=outer if row else inner
            var y=y1 if row else y0
            var p=Vec3(shore.x*radius,y,shore.z*radius)
            _=m.add_vertex(p,Vec3(0,1,0),p.x*uvscale,p.z*uvscale,c1 if row else c0)
        if i:
            var k=start+i*2
            m.add_quad(k-2,k-1,k+1,k)

def corrugation_normal(x:Float32,z:Float32) -> Vec3:
    return Vec3(.018*cos(x*.59+z*.21)+.013*sin(z*.71-x*.12),1,
                .034*cos(z*1.29+x*.31)+.012*sin(x*.20-z*.73)).normalized()

def pan_banks(mut stage:Stage3D,normal:Int):
    var banks=MeshBuilder()
    var mirrors=MeshBuilder()
    for j in range(4):
        for i in range(7):
            var x=Float32(i-3)*19+76
            var z=Float32(j)*15+82
            var k=i*11+j*7
            var col=UInt32(0xff849e99) if k%3 else UInt32(0xff9a8d84)
            # Brine of different salinity takes on celadon, blush and ochre tones.
            if k%7==1: col=0xffa6887c
            var a=mirrors.mesh.vertex_count()
            for corner in range(4):
                var px=x+Float32(2*(corner%2)-1)*9.3
                var pz=z+Float32(2*(corner//2)-1)*7.3
                _=mirrors.add_vertex(Vec3(px,.14,pz),corrugation_normal(px,pz),
                                     px*.11,pz*.11,col)
            mirrors.add_quad(a,a+2,a+3,a+1)
            for rail in range(2):
                if rail:
                    box(banks,x-9.46,-.31,z,.45,.70,15.2,0xffd6c8aa)
                    box(banks,x-9.46,.39,z,.25,.075,15.15,0xffe9dbc6)
                else:
                    box(banks,x,-.31,z+7.5,19,.70,.47,0xffc6b39e)
                    box(banks,x,.39,z+7.5,19,.075,.29,0xffddcbb8)
            if i==6: box(banks,x+9.46,-.31,z,.45,.75,15.2,0xffd6c8aa)
            if j==0: box(banks,x,-.31,z-7.5,19,.75,.47,0xffc6b39e)
    _=stage.add(banks^.finish(),mat_pbr(Vec3(.96,.97,.95),roughness=.78),name="Crystalline saltern levees")
    _=stage.add(mirrors^.finish(),mat_pbr(Vec3(.81,.88,.91),roughness=.31,metallic=.14,normal_tex=normal,clearcoat=.28),cast_shadows=False,name="Solar evaporation ponds")

def lagoon(mut stage:Stage3D) raises:
    var crust=MeshBuilder()
    var water=MeshBuilder()
    var bed=MeshBuilder()
    var brine=UInt32(0xff91aeb2)
    var shallows=UInt32(0xffbac3b5)
    # The deep pocket is an optical volume for the reflected buildings. A sloping
    # bed masks it naturally in the intertidal strip, including low camera angles.
    ring(bed,0,.70,-42,-39,0xff718e94,0xff839b9a,.04)
    ring(bed,.70,.87,-39,-21,0xff839b9a,0xff96a9a3,.04)
    ring(bed,.87,.95,-21,-3,0xff96a9a3,shallows,.04)
    ring(crust,.95,.985,-3,-.68,0xffb2b9a6,0xffc6c2af,.046)
    ring(crust,.985,1.0,-.68,-.28,0xffc6c2af,0xffe0dac8,.046)
    ring(crust,1.0,1.016,-.28,.12,0xffe0dac8,0xfff2e6d1,.046)
    ring(crust,1.016,1.035,.12,-.02,0xfff2e6d1,0xffe0d2bb,.046)
    ring(crust,1.035,1.075,-.02,-.31,0xffe0d2bb,0xffe4dacd,.046)
    ring(crust,1.075,1.48,-.31,-.31,0xffe4dacd,0xfff1eae2,.046)
    ring(crust,1.48,7.4,-.31,-.31,0xfff1eae2,0xfff1eae2,.046)
    var salt=stage.load_texture(ART+"salt.jpg")
    var salt_normal=stage.load_texture(ART+"salt-normal.jpg","normal")
    var normal=stage.load_texture(ART+"brine-ripples.jpg","normal")
    _=stage.add(bed^.finish(),mat_pbr(Vec3(.61,.75,.77),roughness=.56),cast_shadows=False,name="Anchorage bed")
    _=stage.add(crust^.finish(),mat_pbr(Vec3(.98,.98,1),roughness=.76,albedo_tex=salt,normal_tex=salt_normal),cast_shadows=False,name="Evaporite and wet salt margin")
    for j in range(18):
        var t=Float32(j)/17*1.012
        for i in range(SEGMENTS+1):
            var p=rim(Float32(i)*TAU/Float32(SEGMENTS))*t
            p.y=TIDE+.009*sin(p.z*1.29+p.x*.31)
            var c=brine if j<16 else shallows
            var k=water.add_vertex(p,corrugation_normal(p.x,p.z),p.x*.043,p.z*.043,c)
            if j and i: water.add_quad(k-SEGMENTS-2,k-SEGMENTS-1,k,k-1)
    var film=mat_pbr(Vec3(.43,.61,.65),roughness=.25,normal_tex=normal,clearcoat=.12,opacity=.47)
    film.asset.flags |= MAT_FLAG_ALPHA_BLEND | MAT_FLAG_DOUBLE_SIDED
    film.asset.alpha_cutoff=0
    _=stage.add(water^.finish(),film,cast_shadows=False,name="Brine and wind ripples")
    pan_banks(stage,normal)
