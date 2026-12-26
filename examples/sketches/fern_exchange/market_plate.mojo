"""Editable Exchange Hall and Copper Bazaar market, with an open central aisle."""
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_pbr
from flint.sketch import Stage3D
from craft import BRASS, IRON, OXIDE, arch, block, quad, rod
from exchange_hall import ART, pillar, scroll

def main() raises:
    var stage=Stage3D("Fern Exchange Market",width=1080,height=760,mood="overcast_studio")
    stage.set_background(Vec3(.22,.27,.245))
    stage.sun(azimuth_deg=28,elevation_deg=46,color=Vec3(1,.88,.72),intensity=2)
    _=stage.set_environment_map(ART+"glasshouse.hdr")
    stage.set_environment_intensity(.66)
    var floor=MeshBuilder(double_sided=True)
    var timber=MeshBuilder()
    var iron=MeshBuilder()
    var canvas=MeshBuilder(double_sided=True)
    var garden=MeshBuilder(double_sided=True)
    var glass=MeshBuilder(double_sided=True)
    var seeds=MeshBuilder(double_sided=True)
    var factors=MeshBuilder(double_sided=True)
    for col in range(6):
        var x=Float32(col)*5.2
        for row in range(2):
            var sign=Float32(1-2*row)
            var z= -sign*3.4
            var end=x+2.60
            quad(floor,Vec3(x-2.6,0,z-sign*2.05),Vec3(end,0,z-sign*2.05),Vec3(end,0,0),Vec3(x-2.6,0,0),0xffffffff)
            var back=z-sign*1.63
            var a=Vec3(x-sign*2.49,0,back)
            var b=Vec3(x+sign*2.49,0,back)
            if col<3:
                quad(seeds,a,b,b+Vec3(0,3.72,0),a+Vec3(0,3.72,0),0xffffffff)
            else:
                quad(factors,a,b,b+Vec3(0,3.72,0),a+Vec3(0,3.72,0),0xffffffff)
            var seed_bay = col == 0 and row == 0
            if seed_bay:
                for side in [-1,1]:
                    block(timber,x+Float32(side)*1.185,.48,z,1.21,.88,1.17,0xff84644e)
                    block(timber,x+Float32(side)*1.185,.48,z+sign*.60,.98,.62,.064,0xffad8a65)
            else:
                block(timber,x,.48,z,3.58,.88,1.17,0xff84644e)
            block(timber,x,.97,z,3.80,.12,1.35,0xffc2a482)
            block(timber,x,1.935,z-sign*1.16,3.64,.13,.82,0xffb89a73)
            block(timber,x,3.76,back,5.19,.17,.22,0xff634937)
            for panel in range(4):
                if seed_bay:
                    break
                block(timber,x+(Float32(panel)-1.5)*.88,.48,z+sign*.60,.72,.62,.064,0xffad8a65)
            rod(iron,Vec3(x-1.88,.93,z+sign*.66),Vec3(x+1.88,.93,z+sign*.66),.024,BRASS)
            for j in range(2):
                var s=Float32(2*j-1)
                var xx=x+s*2.04
                pillar(iron,xx,z-sign*.63,2.86)
                rod(iron,Vec3(x+s*1.48,1.52,back),Vec3(x+s*1.48,1.87,z-sign*.83),.034,BRASS)
                if col<3:
                    scroll(iron,xx,2.77,z-sign*.63,.37,-s)
            if col<3:
                arch(iron,x,2.88,z-sign*.63,2.04,.78,.067,IRON)
                arch(iron,x,2.88,z-sign*.63,1.98,.70,.028,BRASS)
            else:
                var dye=UInt32(0xff8e4741 if row==0 else 0xff718573)
                for k in range(12):
                    var x0=x-2.4+Float32(k)*.40
                    var colr=dye if k%2==0 else UInt32(0xffdbc7a1)
                    var u=Vec3(x0,3.34,back)
                    var v=Vec3(x0,2.85,z+sign*.57)
                    var w=Vec3(.40,0,0)
                    quad(canvas,u,u+w,v+w,v,colr)
                    quad(canvas,v,v+w,v+w-Vec3(0,.13,0),v-Vec3(0,.13,0),colr)
        # Opposite shopfronts share arched roof trusses over the promenade.
        var xx=x-2.54
        for k in range(2):
            var h=Float32(1-2*k)*4.97
            rod(iron,Vec3(xx,0,h),Vec3(xx,3.75,h),.083,OXIDE)
            rod(iron,Vec3(xx,3.75,h),Vec3(xx,5.58,0),.067,IRON)
            rod(iron,Vec3(xx,3.31,h),Vec3(xx,4.85,0),.042,BRASS)
        for side in range(2):
            var sz=Float32(2*side-1)
            for section in range(3):
                var start=Float32(section)/3
                var finish=Float32(section+1)/3
                var e=Vec3(xx,5.59-1.82*start,sz*4.97*start)
                var f=Vec3(xx,5.59-1.82*finish,sz*4.97*finish)
                var across=Vec3(5.18,0,0)
                quad(glass,e,f,f+across,e+across,0xffbdcabe)
                rod(iron,f,f+across,.030,OXIDE)
    for side in range(2):
        var end=Float32(-2.66 if side==0 else 28.66)
        var advance=Float32(1-2*side)*.10
        var left=Vec3(end,0,-5.05)
        var right=Vec3(end,0,5.05)
        quad(garden,left,right,right+Vec3(0,4.95,0),left+Vec3(0,4.95,0),0xffffffff)
        for bar in range(9):
            var zz=Float32(bar-4)*1.22
            rod(iron,Vec3(end+advance,0,zz),Vec3(end+advance,4.66,zz),.041,OXIDE)
        for level in range(3):
            var hh=.94+Float32(level)*1.24
            rod(iron,Vec3(end+advance,hh,-5),Vec3(end+advance,hh,5),.042,BRASS)
    _=stage.add(garden^.finish(),mat_pbr(Vec3(.80,.87,.75),roughness=.84,albedo_tex=stage.load_texture(ART+"winter-garden.jpg")),name="Winter garden end windows")
    _=stage.add(glass^.finish(),mat_pbr(Vec3(.70,.80,.74),roughness=.38,opacity=.37,albedo_tex=stage.load_texture(ART+"rolled-glass.jpg")),cast_shadows=False,name="Clerestory glass")
    _=stage.add(floor^.finish(),mat_pbr(Vec3(.78,.80,.75),roughness=.59,albedo_tex=stage.load_texture(ART+"slate.jpg")),name="Market flagstones")
    _=stage.add(timber^.finish(),mat_pbr(Vec3(.95,.90,.81),roughness=.56,albedo_tex=stage.load_texture(ART+"joinery-grain.jpg")),name="Walnut counters and upper shelves")
    _=stage.add(iron^.finish(),mat_pbr(Vec3(.89,.86,.74),metallic=.55,roughness=.44),name="Arcade ironwork")
    _=stage.add(canvas^.finish(),mat_pbr(Vec3(.96,.92,.86),roughness=.95),name="Bazaar awnings")
    _=stage.add(seeds^.finish(),mat_pbr(Vec3(1,1,1),roughness=.87,albedo_tex=stage.load_texture(ART+"seed-merchant.jpg")),name="Exchange Hall shops")
    _=stage.add(factors^.finish(),mat_pbr(Vec3(1,1,1),roughness=.86,albedo_tex=stage.load_texture(ART+"brass-factors.jpg")),name="Copper Bazaar cabinets")
    stage.set_camera(Vec3(-2,2.45,.85),Vec3(6,1.35,-1.05),fov_deg=44)
    stage.run()
