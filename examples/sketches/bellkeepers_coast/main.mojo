"""Bellkeeper's Coast. Harbor scenery and actors are original Blender meshes."""
from std.math import cos, sin, sqrt, max, min
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D

comptime ASSETS="examples/sketches/bellkeepers_coast/assets/"
comptime TAU=Float32(6.283185307)


def sheet(mut mesh: MeshBuilder, a: Vec3, b: Vec3, c: Vec3, d: Vec3, color: UInt32):
    var n=Vec3(0,1,0)
    var j=mesh.add_vertex(a,n,0,0,color)
    _=mesh.add_vertex(b,n,1,0,color)
    _=mesh.add_vertex(c,n,1,1,color)
    _=mesh.add_vertex(d,n,0,1,color)
    mesh.add_quad(j,j+1,j+2,j+3)


def sky(mut stage: Stage3D) raises:
    var mesh=MeshBuilder()
    var up=Vec3(0,1,0)
    for i in range(96):
        var a=TAU*Float32(i)/96
        var b=TAU*Float32(i+1)/96
        var p=Vec3(112*cos(a),-2.8,112*sin(a))
        var q=Vec3(112*cos(b),-2.8,112*sin(b))
        var rise=Vec3(0,48,0)
        var u=.72+Float32(i)/32
        var v=.72+Float32(i+1)/32
        var j=mesh.add_vertex(p,up,u,1)
        _=mesh.add_vertex(q,up,v,1)
        _=mesh.add_vertex(q+rise,up,v,0)
        _=mesh.add_vertex(p+rise,up,u,0)
        mesh.add_quad(j,j+1,j+2,j+3)
        var top=Vec3(0,160,0)
        var cap=mesh.add_vertex(p+rise,up,u,0)
        _=mesh.add_vertex(q+rise,up,v,0)
        _=mesh.add_vertex(q+top,up,v,0)
        _=mesh.add_vertex(p+top,up,u,0)
        mesh.add_quad(cap,cap+1,cap+2,cap+3)
    var horizon=stage.load_texture(ASSETS+"maritime-sky.jpg")
    var paper=mat_pbr(Vec3(.04,.04,.04),roughness=1,albedo_tex=horizon)
    paper.asset.emissive=Vec3(1.1,1.1,1.1)
    _=stage.add(mesh^.finish(),paper,name="Maritime sky")


def bay(mut stage: Stage3D) raises:
    var sea=MeshBuilder()
    var n=Vec3(0,1,0)
    # Continuous color gradients over the shoals and deeper water.
    for j in range(81):
        for i in range(81):
            var x=Float32(i-40)*3.4
            var z=Float32(j-40)*3.4
            var s=.5+.23*sin(x*.12+z*.08)+.16*cos(z*.19-x*.09)+.09*cos(x*.21)
            var from_quay=sqrt(((x+23)/9)**2+((z+1)/12)**2)
            var from_light=sqrt(((x-19)/8.4)**2+((z-16)/8.9)**2)
            var shoal=max(Float32(0),min(Float32(1),2.1-min(from_quay,from_light)))
            var tint=UInt32(0xff000000)+UInt32(49+s*34+shoal*49)*0x10000+UInt32(129+s*48+shoal*31)*0x100+UInt32(155+s*40+shoal*8)
            _=sea.add_vertex(Vec3(x,0,z),n,x/8,z/8,tint)
    for j in range(80):
        for i in range(80):
            var k=j*81+i
            sea.add_quad(k,k+81,k+82,k+1)
    _=stage.add(sea^.finish(),mat_pbr(Vec3(1,1,1),roughness=.38,albedo_tex=stage.load_texture(ASSETS+"sea-ripples.jpg"),normal_tex=stage.load_texture(ASSETS+"sea-normal.png")),pos=Vec3(0,1.3,0),name="Sea")
    var glints=MeshBuilder()
    for k in range(600):
        var x=Float32((k*137)%347)*.39-64
        var z=Float32((k*k*31+k*73)%541)*.24-41
        var w=.24+Float32(k%9)*.11
        var p=Vec3(x,0,z)
        sheet(glints,p-Vec3(w,0,0),p+Vec3(-w*.42,0,.038),p+Vec3(w,0,.05),p+Vec3(w*.41,0,-.03),0xFFA4D5CC)
    _=stage.add(glints^.finish(),mat_pbr(Vec3(1,1,1),roughness=.6),pos=Vec3(0,1.32,0),name="Water glints")
    var wash=MeshBuilder()
    for island in range(2):
        var cx=Float32(-23) if island==0 else Float32(19)
        var cz=Float32(-1) if island==0 else Float32(16)
        var rx=Float32(8.5) if island==0 else Float32(7.8)
        var rz=Float32(12) if island==0 else Float32(8.4)
        for k in range(124):
            var a=Float32(k)*TAU/124
            var b=a+.034+.011*sin(Float32(k)*2.4)
            var shape=1.08+.055*sin(3*a+cx*.13+cz*.37)+.045*sin(7*a)
            var p=Vec3(cx+rx*shape*cos(a),0,cz+rz*shape*sin(a))
            var q=Vec3(cx+rx*shape*cos(b),0,cz+rz*shape*sin(b))
            var edge=Vec3(.14*cos(a),0,.14*sin(a))
            sheet(wash,p,q,q+edge*.2,p+edge,0xFFC1DFCF)
    _=stage.add(wash^.finish(),mat_pbr(Vec3(1,1,1)),name="Shore wash")
    var wake=MeshBuilder()
    for k in range(12):
        for i in range(2):
            var side=Float32(2*i-1)
            var d=Float32(k)*.25
            var p=Vec3(side*(.65+.35*d),0,-.70-d)
            var q=p+Vec3(side*.21,0,-.31)
            var width=Vec3(side*(.11-.006*d),0,.03)
            sheet(wake,p,q,q+width*.18,p+width,0xFFBBD9CD)
    _=stage.add(wake^.finish(),mat_pbr(Vec3(1,1,1)),pos=Vec3(0,-6,0),name="Oar wake")
    var ripple=MeshBuilder()
    for i in range(80):
        var a=TAU*Float32(i)/80
        var b=TAU*Float32(i+1)/80
        var u=Vec3(cos(a),0,sin(a))
        var v=Vec3(cos(b),0,sin(b))
        sheet(ripple,u,v,v*.984,u*.984,0xFFF4E5B0)
    _=stage.add(ripple^.finish(),mat_pbr(Vec3(1,1,1)),pos=Vec3(0,-3,0),name="Bell ripple")


def model(mut stage: Stage3D, file: String, name: String, at: Vec3) raises:
    var handle=stage.load_model(ASSETS+file+".glb")
    if handle<0: raise Error("Missing harbor model "+file)
    _=stage.set_name(handle,name)
    stage.set_pos(handle,at)


def main() raises:
    var stage=Stage3D("The Bellkeeper’s Coast",width=1152,height=720,mood="overcast_studio")
    stage.set_background(Vec3(.76,.85,.88))
    stage.set_environment_intensity(2.35)
    stage.set_exposure(1.88)
    stage.sun(azimuth_deg=-48,elevation_deg=34,color=Vec3(1,.83,.67),intensity=2.85)
    sky(stage)
    bay(stage)
    model(stage,"harbor","Harbor",Vec3())
    model(stage,"bell","Quay bell",Vec3(-9,4.79,-2.72))
    model(stage,"bell","Foundry bell",Vec3(5.9,4.87,-8.32))
    model(stage,"skiff","Skiff",Vec3(-4.5,1.37,-4))
    model(stage,"pilot","Pilot",Vec3(-10,2.04,-4))
    model(stage,"rower","Seated pilot",Vec3(0,-8,0))
    model(stage,"port","Port oar",Vec3(-5.27,1.92,-4))
    model(stage,"starboard","Starboard oar",Vec3(-3.73,1.92,-4))
    model(stage,"keeper","Keeper",Vec3(9,2.04,10.7))
    for i in range(2):
        var suffix=" left" if i==0 else " right"
        var arm="sleeve-left" if i==0 else "sleeve-right"
        var side=Float32(2*i-1)
        model(stage,arm,"Sleeve"+suffix,Vec3(-10+side*.285,3.46,-4))
        model(stage,"thigh","Thigh"+suffix,Vec3(-10+side*.148,2.86,-4))
        model(stage,"boot","Boot"+suffix,Vec3(-10+side*.148,2.47,-4))
    model(stage,"float","Quay float",Vec3(-3.4,1.3,-1.9))
    model(stage,"float","Lighthouse float",Vec3(.7,1.3,7.6))
    model(stage,"float","Foundry float",Vec3(4,1.3,-9.7))
    model(stage,"fishbox","Quay fish box",Vec3(-10,2.26,-4.85))
    model(stage,"fishbox","Station fish box",Vec3(8.1,2.26,9.82))
    var shade=MeshBuilder()
    for i in range(32):
        var a=Float32(i)*TAU/32
        var b=Float32(i+1)*TAU/32
        var up=Vec3(0,1,0)
        var j=shade.add_vertex(Vec3(0,0,0),up,0,0,0xEBFFFFFF)
        _=shade.add_vertex(Vec3(.43*cos(b),0,.33*sin(b)),up,0,0,0x00FFFFFF)
        _=shade.add_vertex(Vec3(.43*cos(a),0,.33*sin(a)),up,0,0,0x00FFFFFF)
        shade.add_tri(j,j+1,j+2)
    _=stage.add(shade^.finish(),mat_pbr(Vec3(.029,.044,.052),opacity=.52),name="Boot shadow")
    stage.set_camera(Vec3(-10,8,-22),Vec3(1,3.3,4),fov_deg=48)
    stage.run()
