"""The miller's parterre and the induction junction on the robot-city promenade."""
from std.math import cos, sin
from flint.assets.mesh_builder import MeshBuilder
from flint.core.math import Vec3
from flint.procedural.textures import mat_emissive, mat_pbr
from flint.render.material_graph import MAT_FLAG_ALPHA_MASKED, MAT_FLAG_DOUBLE_SIDED
from flint.sketch import Stage3D
from garden_workshop import garden_irrigator, junction_tester
from botany import crown, ground_cover, leaf, variation
from craft import BRASS, IRON, PI, block, quad, rod

comptime ART_DIR = "examples/sketches/fern_exchange/"
comptime TAU = Float32(6.2831853)
comptime OXBLOOD = UInt32(0xff993f33)
comptime CAST = UInt32(0xff343c43)
comptime COPING = UInt32(0xffaba48e)
comptime LILAC = UInt32(0xffb9a0f1)

def floor_patch(mut m: MeshBuilder, x0: Float32, x1: Float32, z0: Float32, z1: Float32):
    var a = m.mesh.vertex_count()
    var n = Vec3(0,1,0)
    for j in range(4):
        var x = x0 if j==0 or j==3 else x1
        var z = z1 if j<2 else z0
        _=m.add_vertex(Vec3(x,0,z),n,(x+9.5)/19,(z+10)/20)
    m.add_quad(a,a+1,a+2,a+3)

def annulus(mut m: MeshBuilder, y: Float32, x: Float32, z: Float32, ri: Float32, ro: Float32, col: UInt32, count: Int=40):
    for j in range(count):
        var a=TAU*Float32(j)/Float32(count)
        var b=TAU*Float32(j+1)/Float32(count)
        var center=Vec3(x,y,z)
        var u=Vec3(cos(a),0,sin(a))
        var v=Vec3(cos(b),0,sin(b))
        quad(m,center+u*ri,center+v*ri,center+v*ro,center+u*ro,col)

def wheel_rim(mut m: MeshBuilder,r: Float32,z: Float32,width: Float32,thick: Float32,color: UInt32):
    for j in range(40):
        var a=Float32(j)*TAU/40
        var b=Float32(j+1)*TAU/40
        var u=Vec3(cos(a),sin(a),0)
        var v=Vec3(cos(b),sin(b),0)
        var front=Vec3(0,0,z+thick*.5)
        var back=Vec3(0,0,z-thick*.5)
        quad(m,front+u*r,front+v*r,front+v*(r-width),front+u*(r-width),color)
        quad(m,back+u*(r-width),back+v*(r-width),back+v*r,back+u*r,color)
        quad(m,front+u*r,back+u*r,back+v*r,front+v*r,color)
        quad(m,front+v*(r-width),back+v*(r-width),back+u*(r-width),front+u*(r-width),color)

def millwheel(mut wheel: MeshBuilder):
    for side in range(2):
        var s=Float32(2*side-1)
        var f=Vec3(0,0,.60*s)
        wheel_rim(wheel,2.28,f.z,.20,.12,OXBLOOD)
        wheel_rim(wheel,1.82,f.z,.105,.085,0xff713b34)
        for j in range(12):
            var a=Float32(j)*TAU/12
            var u=Vec3(cos(a),sin(a),0)
            var v=Vec3(-sin(a),cos(a),0)
            var inner=f+u*.28
            var outer=f+u*2.16+v*.22
            var d=Vec3(0,0,.09)
            var p=inner-v*.11
            var q=inner+v*.11
            var r=outer+v*.067
            var t=outer-v*.067
            quad(wheel,p,q,r,t,0xffa64c37)
            quad(wheel,t,r,q+d,p+d,0xff884536)
            quad(wheel,p,p+d,t+d,t,0xff713c32)
            quad(wheel,q,r,r+d,q+d,0xff8e503b)
            var bolt=f+u*2.18+Vec3(0,0,s*.072)
            wheel.add_cylinder(bolt,bolt+Vec3(0,0,s*.035),.056,.056,segments=7,color=0xffb38e68)
    for j in range(24):
        var a=Float32(j)*TAU/24
        var u=Vec3(cos(a),sin(a),0)
        var v=Vec3(-sin(a),cos(a),0)
        var p=u*2.21-v*.098
        var q=u*1.84+v*.081
        var half=Vec3(0,0,.59)
        quad(wheel,p-half,p+half,q+half,q-half,0xff9f5546)
        rod(wheel,p-half,p+half,.033,0xffb66b51)
    wheel.add_cylinder(Vec3(0,0,-.82),Vec3(0,0,.82),.34,.34,segments=24,color=CAST)
    for s in range(2):
        var sign=Float32(s*2-1)
        var p=Vec3(0,0,sign*.83)
        wheel.add_cylinder(p,p+Vec3(0,0,sign*.083),.255,.214,segments=20,color=BRASS)
        wheel.add_cylinder(p+Vec3(0,0,sign*.083),p+Vec3(0,0,sign*.15),.152,.14,segments=12,color=CAST)

def garden_lattice(mut iron: MeshBuilder,mut foliage: MeshBuilder):
    # An octagonal wisteria house at the rear of the parterre.
    var center=Vec3(6.48,0,-4.05)
    for j in range(10):
        var a=Float32(j)*TAU/10
        var b=Float32(j+1)*TAU/10
        var p=center+Vec3(2.36*cos(a),0,2.90*sin(a))
        var q=center+Vec3(2.36*cos(b),0,2.90*sin(b))
        var top=p+Vec3(0,3.70,0)
        rod(iron,p,top,.062,0xff644c3e)
        for k in range(4):
            if j==5 and k<2: continue
            var up=Vec3(0,.47+Float32(k)*1.02,0)
            rod(iron,p+up,q+up,.034,IRON)
        var peak=center+Vec3(.12,4.85,0)
        var last=top
        for k in range(1,7):
            var t=Float32(k)/6
            var point=top*(1-t)+peak*t+Vec3(0,.50*sin(PI*t),0)
            rod(iron,last,point,.045,IRON)
            last=point
        for k in range(7):
            var t=Float32(k)/7
            var root=top*(1-t)+(q+Vec3(0,3.7,0))*t+Vec3(0,-.18*sin(t*PI),0)
            for n in range(4):
                var angle=a+.6*Float32(n)+variation(k+j,n)*3
                leaf(foliage,root,angle,.36+.18*variation(n,k),-.19,.09,.24,.56,3+(k+n)%2,0xffa8ba79,3)
            if (k+j)%3!=0: continue
            for n in range(6):
                var v=Float32(n)/6
                leaf(foliage,root+Vec3(0,-v*.54,0),a+v*15,.17-.09*v,-.16,.02,.14-.06*v,.4,6,0xffc8abc5,3)

def enclose(mut walls: MeshBuilder,mut frame: MeshBuilder,mut lamps: MeshBuilder,industrial: Bool):
    var base=Float32(-9.5) if industrial else Float32(0)
    for side in range(2):
        var sign=Float32(side*2-1)
        var x=9.40*sign
        for bay in range(6):
            var z=-9.96+3.32*Float32(bay)
            var a=Vec3(x,base,z)
            var b=a+Vec3(0,0,3.32)
            var h=Float32(3.31) if bay<4 else Float32(2.3)
            var up=Vec3(0,h-base,0)
            quad(walls,a,b,b+up,a+up,0xffc4c4bc)
            rod(frame,a,a+up,.075,IRON)
            rod(frame,a+up,b+up,.075,IRON)
            if industrial:
                for k in range(4):
                    var e=Vec3(x-sign*.12,-7.9+Float32(k)*3.07,z)
                    rod(frame,e,e+Vec3(0,0,3.32),.094,CAST)
                    if (bay+k)%4!=0:
                        var lamp=e+Vec3(-sign*.035,.46,.39)
                        rod(lamps,lamp,lamp+Vec3(0,0,.65),.030,0xffced0df)
            else:
                rod(frame,a+Vec3(0,1.4,0),b+Vec3(0,1.4,0),.035,IRON)
        for bay in range(2):
            var x0=sign*(3.3+Float32(bay)*3.04)
            var a=Vec3(x0,base,-9.85)
            var b=a+Vec3(sign*3.04,0,0)
            var up=Vec3(0,4.06-base,0)
            quad(walls,a,b,b+up,a+up,0xffccc9bf)
            rod(frame,a,a+up,.08,IRON)
            rod(frame,a+up,b+up,.08,IRON)
            if industrial:
                for k in range(4):
                    var e=Vec3(x0,-7.12+Float32(k)*3.11,-9.72)
                    rod(frame,e,e+Vec3(sign*3.04,0,0),.095,CAST)
                    rod(lamps,e+Vec3(sign*.31,.44,.04),e+Vec3(sign*.79,.44,.04),.032,LILAC)
    if industrial:
        quad(walls,Vec3(-9.5,base,-9.99),Vec3(-9.5,base,9.99),Vec3(9.5,base,9.99),Vec3(9.5,base,-9.99),0xff67616f)

def spill_edge(t: Float32)->Vec3:
    if t<.52:
        var angle=t/.52*PI*.397
        return Vec3(-6.45+2.47*sin(angle),1.28+2.47*cos(angle),1.00)
    # The sheet leaves the rim with outward momentum and breaks into spray below.
    var v=(t-.52)/.48
    return Vec3(-4.11+.37*v,2.07-.76*v-1.89*v*v,1.00-.07*v)

def beech_card(mut m: MeshBuilder,root: Vec3,a: Float32,width: Float32,span: Float32,tile: Int,pitch: Float32):
    # The branching spray rises and curves towards the light around its twig.
    var across=Vec3(-sin(a),0,cos(a))*width
    var outdir=Vec3(cos(a),pitch,sin(a)).normalized()*span
    var base=root-across*.50
    var mid=base+outdir*.5+Vec3(0,.14,0)
    var tip=base+outdir
    var normal=Vec3(-cos(a)*pitch,1,-sin(a)*pitch).normalized()
    var k=m.mesh.vertex_count()
    var u=Float32(tile%2)*.5
    var v=Float32(tile//2)*.5
    for row in range(3):
        var p=base if row==0 else (mid if row==1 else tip)
        var uv=v+.494-Float32(row)*.244
        _=m.add_vertex(p,normal,u+.005,uv)
        _=m.add_vertex(p+across,normal,u+.495,uv)
    m.add_quad(k,k+1,k+3,k+2)
    m.add_quad(k+2,k+3,k+5,k+4)

def orchard(mut wood: MeshBuilder,mut cards: MeshBuilder,root: Vec3,scale: Float32,seed: Int):
    var elbow=root+Vec3(.27,1.56,.12)*scale
    var crownpoint=elbow+Vec3(-.19,1.01,.28)*scale
    wood.add_cylinder(root,elbow,.21*scale,.142*scale,segments=10,color=0xff837363)
    wood.add_cylinder(elbow,crownpoint,.15*scale,.11*scale,segments=10,color=0xff8a7864)
    for j in range(8):
        var a=2.39996*Float32(j)+4*variation(seed,1)
        var dir=Vec3(cos(a),0,sin(a))
        var base=crownpoint if j%3!=0 else elbow
        var shoulder=base+dir*(.61+.34*variation(j,seed))*scale+Vec3(0,.59*scale,0)
        var tip=shoulder+dir*(.42+.32*variation(seed,j))*scale+Vec3(0,.35*scale,0)
        wood.add_cylinder(base,shoulder,.098*scale,.067*scale,segments=7,color=0xff796958)
        wood.add_cylinder(shoulder,tip,.069*scale,.028*scale,segments=6,color=0xff897462)
        for k in range(5):
            var ang=a+Float32(k-2)*.58+.29*variation(k,j)
            var prong=tip+Vec3(cos(ang),.38+.64*variation(seed+k,j),sin(ang))*(.24+.23*variation(j,k))*scale
            rod(wood,tip,prong,.023*scale,0xff887055)
            beech_card(cards,prong,ang,(1.14+.45*variation(k,seed))*scale,(1.05+.57*variation(j,k))*scale,(seed+k+j//3)%4,.30+.66*variation(j,k+seed))
            if k%2==0:
                beech_card(cards,prong,ang+.45,1.06*scale,1.19*scale,(seed+j+k+1)%4,-.34)

def garden_fittings(mut beds: MeshBuilder,mut iron: MeshBuilder,mut wood: MeshBuilder,mut plants: MeshBuilder):
    # Retaining beds follow the path and collect clumps of ferns and leaf litter.
    for side in range(2):
        var s=Float32(side*2-1)
        for bay in range(3):
            var z=Float32(bay)*6.1-7.17
            if side==0 and bay!=0: continue
            var x=s*5.80
            block(beds,x,.14,z,3.28,.25,2.77,0xff5d5543)
            for k in range(5):
                var zz=z+Float32(k-2)*.58
                block(beds,x-s*1.64,.18,zz,.17,.34,.565,COPING)
            for k in range(5):
                var xx=x+Float32(k-2)*.635
                for end in range(2):
                    block(beds,xx,.17,z+Float32(end*2-1)*1.47,.62,.35,.16,0xffa5a08d)
            for k in range(21):
                var p=Vec3(x+(variation(k,bay+side)-.5)*2.98,.26,z+(variation(bay+41*side,k)-.5)*2.56)
                if k%4==0: crown(plants,p,.40+.29*variation(k,side+17),k+bay*6,True)
                else: ground_cover(plants,p,.26+.37*variation(k,side),k+bay*9)
    for s0 in range(2):
        var s=Float32(s0*2-1)
        for k in range(4):
            var x=s*(3.91+Float32(k)*1.48)
            block(beds,x,.22,-8.78,.52,.43,.59,0xff9d9181)
            rod(iron,Vec3(x,.38,-8.78),Vec3(x,3.72,-8.78),.089,0xff766454)
            if k==3: continue
            for tier in range(2):
                var p=Vec3(x,.82+Float32(tier)*2.45,-8.78)
                rod(iron,p,p+Vec3(s*1.48,0,0),.049,0xff806d5a)
            rod(iron,Vec3(x,2.74,-8.78),Vec3(x+s*.58,3.28,-8.78),.036,0xff736751)
            for j in range(7):
                var p=Vec3(x+s*Float32(j)*.21,3.32+.1*sin(Float32(j)), -8.77)
                leaf(plants,p,.92*Float32(j),.49,-.15,.16,.31,.34,3+j%2,0xffc5c18e,3)
    # Smaller relics pick up the ring and paired irrigation line in the footage.
    annulus(beds,.016,0,-1.8,.97,1.08,0xff676c64)
    beds.add_cylinder(Vec3(0,-.062,-1.8),Vec3(0,.018,-1.8),.95,.95,segments=36,color=0xff635c51)
    beds.add_cylinder(Vec3(0,.019,-1.8),Vec3(0,.027,-1.8),.82,.82,segments=36,color=0xff515f5a)
    for k in range(7):
        var angle=Float32(k)*TAU/7
        var rad=Vec3(cos(angle),0,sin(angle))
        var hub=Vec3(0,.032,-1.8)
        rod(iron,hub+rad*.19,hub+rad*.77,.020,0xff979077)
    annulus(iron,.043,0,-1.8,.20,.238,BRASS)
    annulus(iron,.044,0,-1.8,.69,.72,0xff9b8664)
    for j in range(20):
        var a=TAU*Float32(j)/20
        var dir=Vec3(cos(a),0,sin(a))
        var p=Vec3(0,.027,-1.8)+dir*1.12
        rod(iron,p,p+dir*.09,.018,BRASS)
    for j in range(17):
        var x=Float32(j)*.20
        for k in range(2):
            var p=Vec3(x,.019,-1.80+Float32(k)*.077)
            if x<1.4: continue
            rod(iron,p,p+Vec3(.19,0,.012),.017,0xff816e4e)
    for k in range(6):
        var z=Float32(k)*1.15-1.51
        var x=Float32(-3.47)
        block(wood,x,.09,z,.19,.15,.91,0xff9b7355)
        for j in range(2):
            var p=Vec3(x,.182,z+Float32(2*j-1)*.32)
            iron.add_cylinder(p,p+Vec3(0,.013,0),.026,.026,segments=6,color=BRASS)

def wheel_garden(mut stage: Stage3D,cz: Float32) raises:
    garden_irrigator(stage,cz)
    var pos=Vec3(0,0,cz)
    var ground=MeshBuilder()
    floor_patch(ground,-3.60,9.50,-10,10)
    floor_patch(ground,-9.50,-3.60,-10,-2.0)
    floor_patch(ground,-9.50,-3.60,6.4,10)
    var beds=MeshBuilder(double_sided=True)
    var metal=MeshBuilder(double_sided=True)
    var wood=MeshBuilder()
    var foliage=MeshBuilder(double_sided=True)
    var walls=MeshBuilder(double_sided=True)
    enclose(walls,metal,beds,False)
    annulus(beds,.003,0,-1.8,1.30,1.37,BRASS)
    for i in range(2):
        var z=Float32(i)*8.40-2.0
        block(beds,-6.55,-.39,z,5.90,.79,.19,COPING)
    for j in range(9):
        var z=Float32(j)*.93-1.59
        block(beds,-3.62,-.15,z,.21,.34,.91,UInt32(0xffa89b80)+UInt32(j%3)*0x00050301)
        block(beds,-9.42,-.22,z,.17,.47,.91,0xff918a75)
    # Wide footings take the axle load on either bank of the small race.
    for j in range(2):
        var z=1.45+Float32(2*j-1)*.94
        block(beds,-6.45,-.34,z,1.43,.56,.60,0xff867d70)
        block(beds,-6.45,.45,z,.72,1.10,.45,0xff908675)
        block(metal,-6.45,1.16,z,.81,.30,.50,CAST)
    rod(metal,Vec3(-6.45,1.28,.35),Vec3(-6.45,1.28,2.55),.14,CAST)
    block(beds,-8.73,1.23,1.45,1.48,3.96,1.76,0xff857969)
    block(wood,-7.93,3.55,1.45,3.03,.13,1.25,0xff81695b)
    for i in range(2):
        block(wood,-7.93,3.69,1.45+Float32(2*i-1)*.67,3.03,.44,.11,0xff965744)
    for j in range(3):
        var x=Float32(j)*.12+6.16
        block(wood,x,.57,3.49,.105,.11,2.40,0xffb68a60)
    for i in range(2):
        var z=2.64+Float32(i)*1.74
        block(metal,6.30,.29,z,.50,.52,.14,IRON)
        rod(metal,Vec3(6.49,.52,z),Vec3(6.55,1.14,z),.041,IRON)
    block(wood,6.54,.97,3.51,.092,.24,2.40,0xffad8157)
    garden_lattice(metal,foliage)
    garden_fittings(beds,metal,wood,foliage)
    var cards=MeshBuilder(double_sided=True)
    orchard(wood,cards,Vec3(6.52,0,5.79),1.15,11)
    orchard(wood,cards,Vec3(-7.72,0,-4.96),1.03,21)
    orchard(wood,cards,Vec3(8.02,0,-7.39),.96,27)
    orchard(wood,cards,Vec3(-9.02,0,8.99),.67,4)
    var canopy=mat_pbr(Vec3(1,.99,.92),roughness=.82,albedo_tex=stage.load_texture(ART_DIR+"beech-sprays.png"))
    canopy.asset.alpha_cutoff=.29
    canopy.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(cards^.finish(),canopy,pos=pos,cast_shadows=False,name="Copper beech canopy")
    for side in range(2):
        var s=Float32(2*side-1)
        for i in range(10):
            var z=Float32(i)*1.81-8.05
            if side==0 and z> -2.35 and z<6.65: continue
            var x=s*(7.72+variation(i,side)*.50)
            crown(foliage,Vec3(x,.08,z),.69+.21*variation(i,2),17+i)
            ground_cover(foliage,Vec3(s*(4.15+.5*variation(i,3)),.04,z),.31,i+side*21)
        for k in range(3):
            # Old copper beeches with low, naturally forked crowns.
            var z=Float32(k)*6.1-7.0
            if side==0 and k==1: continue
            var root=Vec3(s*(8.30-.31*Float32(k%2)),0,z)
            var split=root+Vec3(.20*s,2.02,.11)
            wood.add_cylinder(root,split,.19,.12,segments=11,color=0xff756951)
            for j in range(7):
                var a=Float32(j)*2.39996+Float32(k)
                var arm=Vec3(cos(a),0,sin(a))
                var joint=split+arm*(.88+variation(j,k)) + Vec3(0,.62+.35*variation(k,j),0)
                wood.add_cylinder(split,joint,.097,.042,segments=8,color=0xff796d52)
                for n in range(3):
                    var twig=joint+arm*.30+Vec3(cos(a+Float32(n)),.25+.25*variation(n,j),sin(a+Float32(n)))*.57
                    rod(wood,joint,twig,.029,0xff736c50)
                    for l in range(5):
                        var tint=UInt32(0xffaeb16b)+UInt32((j+l+k)%4)*0x00060401
                        leaf(foliage,twig,a+Float32(l)*1.21,.48,.14,.15,.29,.39,3+(n+l)%2,tint,3)
    var water=MeshBuilder(double_sided=True)
    quad(water,Vec3(-9.5,-.61,6.4),Vec3(-3.61,-.61,6.4),Vec3(-3.61,-.61,-2),Vec3(-9.5,-.61,-2),0xff9fb7a0)
    var falls=MeshBuilder(double_sided=True)
    var foam=MeshBuilder(double_sided=True)
    for j in range(15):
        var t=Float32(j)/15
        var v=Float32(j+1)/15
        var a=spill_edge(t)
        var b=spill_edge(v)
        for thread in range(9):
            var off=Vec3(.012,.016,Float32(thread)*.129+.030*sin(t*8+Float32(thread)))
            var w=Vec3(0,0,.017+.018*variation(thread,2))
            if (j+thread*3)%9!=0:
                quad(foam,a+off,b+off,b+off+w,a+off+w,0xffd9efed)
        var k=falls.add_vertex(a,Vec3(.2,1,0),0,t)
        _=falls.add_vertex(a+Vec3(0,0,1.01),Vec3(.2,1,0),1,t)
        _=falls.add_vertex(b+Vec3(0,0,1.01),Vec3(.4,1,0),1,v)
        _=falls.add_vertex(b,Vec3(.4,1,0),0,v)
        falls.add_quad(k,k+1,k+2,k+3)
    # Spray breaks away on the viewer-facing lip and on impact at the millpond.
    for j in range(61):
        var t=.47+.53*variation(j,16)
        var p=spill_edge(t)+Vec3(.18*variation(j,17),-.11*variation(j,18),.04+1.19*variation(j,19))
        foam.add_ellipsoid(p,Vec3(.016,.051+.059*variation(j,3),.021),rings=3,segments=4,color=0xffcde2dc)
    for j in range(29):
        var a=Float32(j)*2.39996
        var r=.18+variation(j,6)*.32
        var p=Vec3(-3.96+.55*r*cos(a),-.58,1.56+1.35*r*sin(a))
        water.add_ellipsoid(p,Vec3(.09+variation(j,2)*.19,.035,.083),rings=3,segments=6,color=0xffe0e9dc)
    _=stage.add(walls^.finish(),mat_pbr(Vec3(.85,.88,.77),roughness=.66,albedo_tex=stage.load_texture(ART_DIR+"winter-garden.jpg")),pos=pos,name="Nursery glass and the espalier wall")
    _=stage.add(ground^.finish(),mat_pbr(Vec3(.93,.94,.86),roughness=.76,albedo_tex=stage.load_texture(ART_DIR+"parterre-walk.jpg"),normal_tex=stage.load_texture(ART_DIR+"parterre-relief.jpg","normal")),pos=pos,name="Parterre inlaid stone walk")
    _=stage.add(beds^.finish(),mat_pbr(Vec3(.86,.90,.82),roughness=.79),pos=pos,name="Millrace cut-stone embankment")
    var wear=stage.load_texture(ART_DIR+"iron-wear.jpg")
    _=stage.add(metal^.finish(),mat_pbr(Vec3(.86,.83,.77),roughness=.49,metallic=.38,albedo_tex=wear),pos=pos,name="Wisteria rotunda and railings")
    _=stage.add(wood^.finish(),mat_pbr(Vec3(.93,.89,.78),roughness=.74,albedo_tex=stage.load_texture(ART_DIR+"joinery-grain.jpg")),pos=pos,name="Copper beeches and the gardener's bench")
    var plants=mat_pbr(Vec3(1,.96,.79),roughness=.77,albedo_tex=stage.load_texture(ART_DIR+"herbarium.png"))
    plants.asset.alpha_cutoff=.33
    plants.asset.flags |= MAT_FLAG_ALPHA_MASKED | MAT_FLAG_DOUBLE_SIDED
    _=stage.add(foliage^.finish(),plants,pos=pos,cast_shadows=False,name="Beech, periwinkle and hanging racemes")
    var rotor=MeshBuilder(double_sided=True)
    millwheel(rotor)
    _=stage.add(rotor^.finish(),mat_pbr(Vec3(.99,.89,.79),roughness=.51,metallic=.35,albedo_tex=wear),pos=Vec3(-6.45,1.28,cz+1.45),name="Garden millwheel")
    _=stage.add(water^.finish(),mat_pbr(Vec3(.52,.69,.67),roughness=.24,metallic=.39,clearcoat=.51,albedo_tex=stage.load_texture(ART_DIR+"hydro-pool.jpg")),pos=pos,name="Millpond")
    var spray=mat_pbr(Vec3(.84,.94,.94),roughness=.24,albedo_tex=stage.load_texture(ART_DIR+"garden-spill.png"),opacity=.97)
    spray.asset.emissive=Vec3(.46,.51,.49)
    var froth=mat_pbr(Vec3(.87,.97,1),roughness=.34)
    froth.asset.emissive=Vec3(.32,.39,.39)
    _=stage.add(foam^.finish(),froth,pos=pos,cast_shadows=False,name="White water over the paddles")
    _=stage.add(falls^.finish(),spray,pos=pos,cast_shadows=False,name="Millrace falling sheet")

def coil(mut m: MeshBuilder,p: Vec3,radius: Float32,y0: Float32,rise: Float32,turns: Float32,bar: Float32,col: UInt32):
    var steps=Int(turns*40)
    var prev=p+Vec3(radius,y0,0)
    for j in range(1,steps+1):
        var t=Float32(j)/Float32(steps)
        var a=t*TAU*turns
        var q=p+Vec3(radius*cos(a),y0+t*rise,radius*sin(a))
        rod(m,prev,q,bar,col)
        prev=q

def tower(mut panel: MeshBuilder,mut frame: MeshBuilder,mut glow: MeshBuilder,mut white: MeshBuilder,
         x: Float32,z: Float32,r: Float32,height: Float32,hero: Bool):
    var base=Vec3(x,0,z)
    var bottom=Float32(-8.80)
    var count=24 if hero else 12
    for j in range(count):
        var a=TAU*Float32(j)/Float32(count)
        var b=TAU*Float32(j+1)/Float32(count)
        var u=Vec3(cos(a),0,sin(a))
        var v=Vec3(cos(b),0,sin(b))
        var p=base+u*r+Vec3(0,bottom,0)
        var q=base+v*r+Vec3(0,bottom,0)
        var up=Vec3(0,height-bottom,0)
        quad(panel,q,p,p+up,q+up,0xffa6aabb)
        rod(frame,p,p+up,.048 if hero else Float32(.031),0xff676b7b)
        if hero and j%3==1:
            var anchor=base+u*(r+.045)
            rod(glow,anchor+Vec3(0,.65,0),anchor+Vec3(0,height-.32,0),.038,0xffb8a3eb)
            for k in range(5):
                var y=.63+Float32(k)*.78
                var strip=Vec3(0,y,0)
                rod(glow,base+u*(r+.075)+strip,base+v*(r+.075)+strip,.019,LILAC)
        elif j%3==0:
            for k in range(3):
                var y=bottom+1.24+Float32(k)*3.01
                var b0=base+u*(r+.06)+Vec3(0,y,0)
                rod(white,b0,b0+Vec3(0,.59+.12*Float32(j%3),0),.023,0xffcbdfe7)
    for k in range(5):
        var y=bottom+Float32(k+1)*(height-bottom)/5
        frame.add_cylinder(base+Vec3(0,y-.095,0),base+Vec3(0,y+.095,0),r+.11,r+.11,segments=count,color=0xff5b5964)
    if hero:
        for k in range(3):
            var y=Float32(k)*.22-.43
            frame.add_cylinder(base+Vec3(0,y,0),base+Vec3(0,y+.12,0),r+.38,r+.36,segments=32,color=0xff817681)
            coil(glow,base,r+.36,y+.09,0,1,.033,LILAC)
        coil(white,base,r+.31,-7.8,5.9,2.45,.054,0xffb8a9da)

def branch_point(side: Float32,t: Float32)->Vec3:
    # Service galleries turn away from the central footbridge to meet the outer portals.
    return Vec3(side*(3.34+4.93*t),.38,2.34-5.30*t*t)

def junction_branch(mut deck: MeshBuilder,mut steel: MeshBuilder,mut glow: MeshBuilder,s: Float32):
    for k in range(12):
        var t=Float32(k)/12
        var v=Float32(k+1)/12
        var a=branch_point(s,t)
        var b=branch_point(s,v)
        var ua=Vec3(10.6*t,0,4.93*s).normalized()*.79
        var ub=Vec3(10.6*v,0,4.93*s).normalized()*.79
        quad(deck,a+ua,b+ub,b-ub,a-ua,0xffa6a7b4)
        for side in range(2):
            var sign=Float32(2*side-1)
            var p=a+ua*sign
            var q=b+ub*sign
            quad(steel,p-Vec3(0,.32,0),q-Vec3(0,.32,0),q,p,0xff57565e)
            rod(steel,p+Vec3(0,.58,0),q+Vec3(0,.58,0),.037,0xff89808a)
            rod(steel,p+Vec3(0,.30,0),q+Vec3(0,.30,0),.027,0xff686275)
            if k%2==0: rod(steel,p,p+Vec3(0,.60,0),.042,CAST)
            if k%3==0: rod(glow,p+Vec3(0,.064,0),q+Vec3(0,.064,0),.019,0xffddd0e3)

def gate_lamp(mut steel: MeshBuilder,mut lamps: MeshBuilder,x: Float32,z: Float32):
    var center=Vec3(x,2.41,z)
    for j in range(2):
        var s=Float32(2*j-1)
        rod(steel,Vec3(x+s*1.04,.33,z),center+Vec3(s*1.04,0,0),.165,0xff514955)
        rod(lamps,Vec3(x+s*.92,.36,z+.13),center+Vec3(s*.92,0,.13),.041,0xffe5d9bf)
    for i in range(16):
        var a=PI*Float32(i)/16
        var b=PI*Float32(i+1)/16
        rod(steel,center+Vec3(1.04*cos(a),.76*sin(a),0),center+Vec3(1.04*cos(b),.76*sin(b),0),.16,0xff65535f)
        rod(lamps,center+Vec3(.92*cos(a),.64*sin(a),.13),center+Vec3(.92*cos(b),.64*sin(b),.13),.041,0xffeadbc7)

def induction_windings(mut frame: MeshBuilder,mut cladding: MeshBuilder,mut light: MeshBuilder,mut cold: MeshBuilder):
    var axis=Vec3(6.18,0,-6.33)
    # Flared split housing around the winding head leaves a sliver of light in each seam.
    for tier in range(2):
        var h=1.42+Float32(tier)*2.10
        for j in range(32):
            var a=TAU*(Float32(j)+.07)/32
            var b=TAU*(Float32(j)+.93)/32
            var u=Vec3(cos(a),0,sin(a))
            var v=Vec3(cos(b),0,sin(b))
            var base=axis+Vec3(0,h,0)
            var inner=base+Vec3(0,-.73,0)
            var rim=base+Vec3(0,.10,0)
            quad(cladding,inner+v*2.27,inner+u*2.27,rim+u*2.78,rim+v*2.78,0xff9c9eaa)
            quad(frame,rim+u*2.78,rim+v*2.78,rim+v*2.78+Vec3(0,.16,0),rim+u*2.78+Vec3(0,.16,0),0xff7c707c)
            var collar=base+Vec3(0,.29,0)
            quad(frame,rim+u*2.78+Vec3(0,.16,0),rim+v*2.78+Vec3(0,.16,0),collar+v*2.23,collar+u*2.23,0xff656475)
            if j%3!=0:
                var mid=(u+v).normalized()
                for k in range(3):
                    var height=Float32(k)*.13-.39
                    var radius=2.50+Float32(k)*.085
                    var p=base+Vec3(0,height,0)
                    rod(light,p+u*radius,p+mid*radius,.024,0xffd3bbfa)
            if j%4==0:
                rod(cold,inner+u*2.31+Vec3(0,.02,0),rim+u*2.81,.036,0xffd9d0e0)
                rod(frame,rim+u*2.83,rim+u*2.83+Vec3(0,.3,0),.083,0xffa79082)
    # Ceramic cooling blades trace a broad helix down the well, like the reference shaft.
    for j in range(124):
        var t=Float32(j)/123
        var a=TAU*(.27+1.65*t)
        var u=Vec3(cos(a),0,sin(a))
        var tangent=Vec3(-u.z,0,u.x)
        var p=axis+u*2.56+Vec3(0,.32-9.2*t,0)
        var tip=p+u*.32+Vec3(0,-.67,0)
        quad(cold,p-tangent*.040,p+tangent*.040,tip+tangent*.040,tip-tangent*.040,0xffb9c1d6)
        quad(frame,p+u*.02,p+u*.26+Vec3(0,.04,0),tip+u*.10,tip,0xff9095a5)
    # Twin open conductors bridge from the exciter to an adjacent service column.
    for j in range(4):
        var last=Vec3(6.12+.18*Float32(j),-.75,-9.40)
        for k in range(1,11):
            var t=Float32(k)/10
            var q=Vec3(6.12+.18*Float32(j)+1.83*t,-.75-.81*sin(t*PI),-9.40+3.16*t)
            rod(frame,last,q,.049,0xff856e66)
            last=q

def service_landings(mut frame: MeshBuilder,mut lamps: MeshBuilder,mut pilot: MeshBuilder):
    for side in range(2):
        var s=Float32(2*side-1)
        for j in range(9):
            var z=-9.11+Float32(j)*2.20
            var x=s*3.24
            block(frame,x,.061,z,.18,.12,.18,0xff635d65)
            rod(frame,Vec3(x,.11,z),Vec3(x,.32,z),.061,CAST)
            rod(lamps,Vec3(x,.18,z),Vec3(x,.31,z),.053,0xfff3d3ae)
            block(frame,x,.32,z,.155,.046,.146,0xff645968)
            block(frame,x-s*.22,.013,z,.20,.024,.35,0xff777380)
            for k in range(3):
                block(frame,x-s*.22,.030,z+Float32(k-1)*.09,.165,.016,.018,0xff454851)
        for j in range(6):
            var z=-8.23+Float32(j)*3.40
            var x=s*3.71
            var p=Vec3(x,-1.12,z)
            rod(frame,p,p+Vec3(s*2.83,-2.27,1.40),.17,0xff827c83)
            rod(frame,p,p+Vec3(s*2.83,-2.27,-1.40),.17,0xff827c83)
            block(frame,x,-1.15,z,.46,.31,.62,0xff67626c)
            rod(pilot,p+Vec3(s*.25,-.11,-.21),p+Vec3(s*.25,-.11,.21),.035,LILAC)

def deep_well(mut panel: MeshBuilder,mut frame: MeshBuilder,mut lamps: MeshBuilder):
    # Side stacks recede behind the foreground gallery with descending lit service decks.
    for side in range(2):
        var s=Float32(2*side-1)
        for j in range(4):
            var z=Float32(j)*5.1-7.6
            var near=Vec3(s*8.7,-8.95,z)
            var h=8.2+Float32((j+side)%3)*1.48
            block(panel,near.x+s*.24,near.y+h*.5,near.z,.66,h,1.91,0xffb8bac2)
            for k in range(7):
                var up=Vec3(0,Float32(k)*1.49+.47,0)
                var start=near+up+Vec3(-s*.10,0,-.77)
                rod(frame,start,start+Vec3(0,0,1.54),.080,0xff827c88)
                if (j+k)%3!=0:
                    rod(lamps,start+Vec3(-s*.05,.12,.20),start+Vec3(-s*.05,.12,.80),.028,0xffc6bcd7)
    # Secondary deck below eye level remains visible through gaps between the towers.
    for tier in range(2):
        var y=Float32(tier)*3.18-7.32
        var z=Float32(tier)*5.1-3.94
        block(frame,0,y,z,18.6,.37,1.12,0xff717681)
        for j in range(13):
            var x=Float32(j-6)*1.46
            var p=Vec3(x,y+.19,z+.53)
            rod(frame,p,p+Vec3(0,.66,0),.04,CAST)
            if j<12:
                rod(frame,p+Vec3(0,.65,0),p+Vec3(1.46,.65,0),.041,0xff848593)
                if j%2==0: rod(lamps,p+Vec3(.19,.059,.02),p+Vec3(.81,.059,.02),.022,0xffc1badd)

def violet_junction(mut stage: Stage3D,cz: Float32) raises:
    junction_tester(stage,cz)
    var pos=Vec3(0,0,cz)
    var panel=MeshBuilder(double_sided=True)
    var deck=MeshBuilder(double_sided=True)
    var frame=MeshBuilder(double_sided=True)
    var amber=MeshBuilder()
    var violet=MeshBuilder()
    var ice=MeshBuilder()
    enclose(panel,frame,ice,True)
    # The load-bearing deck is open on both sides above the induction well.
    for i in range(8):
        var z=Float32(i)*2.5-10
        for j in range(3):
            var x=Float32(j)*2.22-3.33
            var p=Vec3(x,0,z+2.5)
            quad(deck,p,p+Vec3(2.22,0,0),p+Vec3(2.22,0,-2.5),p+Vec3(0,0,-2.5),0xffb3b6bd)
    for side in range(2):
        var s=Float32(2*side-1)
        var x=s*3.40
        block(frame,x,-.23,0,.19,.50,20,0xff71737b)
        for k in range(17):
            var z=Float32(k)*1.22-9.80
            if z>1.3 and z<3.55: continue
            var p=Vec3(x,.005,z)
            rod(frame,p,p+Vec3(0,.65,0),.041,0xff626274)
            if k<16 and (z<.6 or z>3.55):
                for j in range(2):
                    var up=Vec3(0,.33+Float32(j)*.28,0)
                    rod(frame,p+up,p+up+Vec3(0,0,1.22),.031,0xff8e828a)
            if k%3==0:
                block(ice,s*3.19,.016,z,.037,.022,.54,0xffd7c4d8)
                block(frame,s*3.19,.012,z+.32,.09,.032,.06,CAST)
            if k%4==0:
                var foot=Vec3(x+s*.22,-5.6,z)
                rod(frame,foot,p-Vec3(0,.22,0),.14,CAST)
                rod(frame,foot,p+Vec3(0,-.24,2.0),.10,0xff535762)
        junction_branch(deck,frame,ice,s)
        gate_lamp(frame,amber,s*8.07,-3.66)
        # Substation casings and cable trays fill the well beneath both balconies.
        for j in range(3):
            var z=Float32(j)*6.70-6.7
            tower(panel,frame,violet,ice,s*8.32,z,1.05,-.80+Float32(j%2)*1.4,False)
        for j in range(4):
            var y=-3.53+.21*Float32(j)
            rod(frame,Vec3(s*6.75,y,-9.99),Vec3(s*6.75,y,9.99),.11,0xff483e4e)
        for j in range(5):
            var z=Float32(j)*3.7-8.7
            rod(frame,Vec3(s*6.77,-3.68,z),Vec3(s*6.77,-2.71,z),.16,0xff8d766c)
    induction_windings(frame,panel,violet,ice)
    service_landings(frame,amber,ice)
    deep_well(panel,frame,ice)
    tower(panel,frame,violet,ice,6.18,-6.33,2.17,5.18,True)
    tower(panel,frame,violet,ice,-6.81,6.5,1.65,1.03,False)
    for k in range(6):
        var x=Float32(k)*.20+3.78
        var p=Vec3(x,-1.5,-8.97)
        rod(frame,p,p+Vec3(0,-4.67,0),.072,0xff88797f)
    # Light from the stationary core and maintenance lamps is localized to the well.
    _=stage.point_light(Vec3(4.25,2.61,cz-5.83),Vec3(.63,.19,1),84,9.8)
    _=stage.point_light(Vec3(-5.94,1.66,cz-3.14),Vec3(1,.70,.45),13,5)
    _=stage.add(deck^.finish(),mat_pbr(Vec3(.80,.84,.91),roughness=.60,metallic=.77,albedo_tex=stage.load_texture(ART_DIR+"junction-deck.jpg"),normal_tex=stage.load_texture(ART_DIR+"junction-relief.jpg","normal"),orm_tex=stage.load_texture(ART_DIR+"junction-surface.jpg","orm")),pos=pos,name="Violet Junction ribbed steel causeway")
    var cladding=mat_pbr(Vec3(.90,.89,.99),roughness=.45,metallic=.29,albedo_tex=stage.load_texture(ART_DIR+"induction-tower.jpg"))
    cladding.asset.emissive=Vec3(.09,.075,.135)
    _=stage.add(panel^.finish(),cladding,pos=pos,name="Induction towers and lift shafts")
    _=stage.add(frame^.finish(),mat_pbr(Vec3(.70,.74,.83),roughness=.44,metallic=.53,albedo_tex=stage.load_texture(ART_DIR+"iron-wear.jpg")),pos=pos,name="Cable well and gallery handrails")
    _=stage.add(violet^.finish(),mat_emissive(Vec3(.65,.24,1),3.2),pos=pos,cast_shadows=False,name="Amethyst induction coils")
    _=stage.add(ice^.finish(),mat_emissive(Vec3(.80,.75,1),1.95),pos=pos,cast_shadows=False,name="Junction pilot lamps")
    _=stage.add(amber^.finish(),mat_emissive(Vec3(1,.74,.47),2.60),pos=pos,cast_shadows=False,name="Maintenance portal lamps")
