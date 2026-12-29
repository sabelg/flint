"""Build the downhill Alder Pass shot, in metres with Y up."""
from std.math import abs, cos, exp, max, min, sin, sqrt, floor
from std.sys import argv
from build_scene import MAPS, TAU, add, chalet_finish, ground, house, panel, rgb, rnd, tex
from flint.assets.jpeg import decode_image_auto
from flint.platform.os import read_bytes
from flint.assets.glb_native import load_native_glb
from flint.assets.glb_writer import write_native_glb
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.meshlet import simplify_mesh_qem
from flint.assets.model import NativeModel, NativeNode, NativeTexture
from flint.core.math import Quat, Vec3
from flint.assets.retopo_bake import retopo_mesh, RetopoConfig
from landscape_recipe import LandscapeRecipe, read_landscape
from natural_light import natural_summit, spruce_bench, weather_outcrop
from flint.procedural import fbm, ridged

comptime MATERIALS = "examples/sketches/alder_pass/materials/"

def saturate(v: Float32) -> Float32:
    return max(Float32(0), min(Float32(1), v))

def path_x(z: Float32) -> Float32:
    return 2.45*sin(z*.125)+2.3*sin(z*.057)+.15

def elevation(x: Float32, z: Float32) -> Float32:
    var near = max(Float32(0),z+47)*.29 + max(Float32(0),z+17)*.13
    var shoulder = max(Float32(0),-x-5.6-.25*max(Float32(0),-z))*.84
    var left = max(Float32(0),x-11.5)*.22
    var noise = fbm(x*.16,z*.16,octaves=4)
    var rut = saturate(1.8-abs(x-path_x(z)))*.22
    var ledges=saturate(shoulder*.25)*(.72*sin(x*.63+z*.24)+.58*fbm(x*.47,z*.42,octaves=4))
    var rim=3.4*exp(-((x+8.1)*(x+8.1)/14+(z-7.3)*(z-7.3)/32))
    return near+shoulder+left+ledges+rim+noise*.40+.29*sin(x*.26+z*.17)-rut

def runoff_axis(z: Float32) -> Float32:
    return path_x(z)+1.08+.27*sin(z*.51)+.14*sin(z*1.4)

def worn_surface(x: Float32,z: Float32) -> Float32:
    var width=(x-runoff_axis(z))/.48
    return elevation(x,z)-.155*exp(-width*width)*saturate((z+46)*.18)

def mountain(x: Float32,z: Float32,band: Int) -> Float32:
    var b = Float32(band)
    var center_z = -106-44*b+6*sin(x*.059+b)+3*sin(x*.14)
    var u = x/(1+b*.40)+b*3
    var left = max(Float32(0),41-abs(u-63)*.57)
    left = max(left, max(Float32(0),29-abs(u-43)*.82))
    var right = max(Float32(0),45-abs(u+57)*.68)
    right = max(right, max(Float32(0),31-abs(u+79)*.93))
    var crown = max(left,right)
    var spur = abs(z-center_z)
    var ridge = ridged(x*.10+z*.05,z*.061,octaves=4)
    var split = fbm(x*.07+z*.065,b+z*.043,octaves=5)
    var height=2+b*4+crown*(1+b*.11)-spur*(.48+.18*ridge)+split*(1+crown*.094)+ridge*1.6
    var front=saturate((z-(-106-44*b))/(26*(1.3+.4*b)))
    return height-(height+5)*front*front*front

def slopes(mut model: NativeModel,texture: Int,clay: Bool):
    for band in range(3):
        var mesh = MeshBuilder(texture=texture, roughness=.96, metallic=0)
        var step = 1.3+.4*Float32(band)
        for row in range(53):
            var z = -106-Float32(band)*44+(Float32(row)-26)*step
            for col in range(219):
                var x = (Float32(col)-109)*step
                var y = mountain(x,z,band)
                var n = Vec3(mountain(x-.45,z,band)-mountain(x+.45,z,band),.9,
                             mountain(x,z-.45,band)-mountain(x,z+.45,band)).normalized()
                var stone = saturate((.80-n.y)*2.0+.18*fbm(x*.28,z*.24))
                var sun = max(Float32(0),n.dot(Vec3(-.74,.44,.48)))
                var tone = 113+105*sun+24*fbm(x*.23,y*.19,octaves=4)
                var haze = Float32(band)*8
                var meadow=saturate((.82-n.y)*-3.5+.60)*saturate((42-y)*.11)
                var c = rgb(tone+26*stone+haze-35*meadow,tone+11+14*stone+haze-17*meadow,tone-8+26*stone+haze*1.22-50*meadow)
                var compression=1-Float32(band)*.14
                var point=Vec3(x*compression,25+(y-25)*compression,17+(z-17)*compression)
                var k = mesh.add_vertex(point,n,(x+y*.47)*.078,(z+y*.73)*.084,0xffaaaaaa if clay else c)
                if row and col: mesh.add_quad(k-220,k-1,k,k-219)
        var ridge=mesh^.finish()
        ridge.emissive_color=Vec3(.20,.26,.32)
        ridge.emissive_strength=(.11+Float32(band)*.18) if not clay else Float32(0)
        add(model,ridge^,"Alpine ridge "+String(band+1))

def distant_pass(mut model: NativeModel,clay: Bool):
    # Three overlapping foothills keep the centre of the pass open to the horizon.
    for band in range(3):
        var b=Float32(band)
        var m=MeshBuilder(double_sided=True,roughness=1,metallic=0)
        for row in range(15):
            var t=Float32(row)/14
            for col in range(129):
                var x=Float32(col-64)*1.2
                var crest=17.8+4.30*b+1.5*sin(x*.115+b)+2.45*cos(x*.068-b*2)+.60*fbm(x*.2,b,octaves=3)
                var z= -105-23*b-18*t+2.6*sin(x*.055+b)
                var y= -1+t*(crest+1)+1.3*sin(x*.07+t*3)*t
                var shade=58+b*14+9*sin(x*.16+t)+5*fbm(x*.17,t*4)
                var k=m.add_vertex(Vec3(x,y,z),Vec3(.12,.49,.87),t,0,rgb(shade,shade+11,shade+15))
                if row and col: m.add_quad(k-130,k-1,k,k-129)
        var hill=m^.finish()
        if not clay:
            hill.emissive_color=Vec3(.065+.023*b,.095+.027*b,.12+.034*b)
            hill.emissive_strength=.37+.09*b
        add(model,hill^,"Distant saddle "+String(band+1))


def summit_angle(u: Float32, along: Float32, take: Int, morning: Bool = False, natural: Bool = False) -> Float32:
    if natural: return natural_summit(u,along)
    var left=saturate(1-abs(u+.54+.035*sin(along*4))/.50)
    var right=saturate(1-abs(u-.59+.045*cos(along*5))/.54)
    if morning:
        var shoulder=.475+.022*cos(along*6)
        right=saturate(1-abs(u-shoulder)/.58)
    var profile=max(left,right)
    var crown=ridged(u*13+along*1.4,along*4.7,octaves=4)
    var cracks=fbm(u*32+along*3.1,along*8.7,octaves=4)
    var saddle= -.053+.012*sin(u*21)+.010*cos(along*9+u*33)
    var peak=saddle+profile*(.227+.007*Float32(take%3)+crown*.018)
    return -.18+saturate(1-abs(along-.55)*2.05)*(.18+peak)+profile*cracks*.026

def lit_limestone(mut model: NativeModel, cliff: Int, take: Int, natural: Bool) -> Int:
    # Bake directional bounce and the cast edge of the summit into the rock's own UVs.
    var t=NativeTexture()
    t.width=1024
    t.height=256
    ref face=model.textures[cliff]
    for row in range(t.height):
        var along=(Float32(row)+.5)/Float32(t.height)
        for col in range(t.width):
            var bearing=((Float32(col)+.5)/Float32(t.width)*2-1)*1.28
            var angle=summit_angle(bearing,along,take,True,natural)
            var nx=(summit_angle(bearing+.001,along,take,True,natural)-summit_angle(bearing-.001,along,take,True,natural))/.002
            var nz=(summit_angle(bearing,along+.003,take,True,natural)-summit_angle(bearing,along-.003,take,True,natural))*145/.156
            var n=Vec3(nx,1,nz).normalized()
            var fissure=fbm(bearing*49+along*3,along*11,octaves=4)
            var aspect=saturate(.49+1.02*n.dot(Vec3(-.87,.36,.34))+.25*fissure)
            var shoulder=saturate((bearing-.315-.070*along+.025*sin(along*8)+fissure*.032)*12)
            var snowline=saturate((angle-.024)*13)
            var sun=(.56+.44*aspect)*shoulder*snowline
            var grain=sample_map(face,bearing*9+along*.65,along*3.4+angle*6)
            var reflectance=.72+.40*grain.x/200+.15*fissure
            if natural:
                var west=exp(-((bearing+.48)*(bearing+.48))/.065)*(.22+.39*aspect)
                var east=saturate((bearing-.16+fissure*.06)*5)
                sun=max(west,east*(.48+.52*aspect))*saturate((angle+.014+.022*fissure)*9.5)
            var stone=(Vec3(56,66,73)*(1-sun)+Vec3(230,196,141)*sun)*reflectance
            t.pixels.append(rgb(stone.x,stone.y,stone.z))
    model.textures.append(t^)
    return len(model.textures)-1

def alpine_summits(mut model: NativeModel, cliff: Int, take: Int, morning: Bool = False, natural: Bool = False):
    var material=lit_limestone(model,cliff,take,natural) if morning else cliff
    var rock=MeshBuilder(texture=material,roughness=.98,metallic=0)
    for row in range(89):
        var along=Float32(row)/88
        for col in range(351):
            var u=Float32(col)/175-1
            var bearing=u*1.28
            var range_z=133+26*along+2.4*sin(bearing*8)
            var angle=summit_angle(bearing,along,take,morning,natural)
            var rise_x=(summit_angle(bearing+.001,along,take,morning,natural)-summit_angle(bearing-.001,along,take,morning,natural))/.002
            var rise_z=(summit_angle(bearing,along+.003,take,morning,natural)-summit_angle(bearing,along-.003,take,morning,natural))*range_z/.156
            var normal=Vec3(rise_x,1,rise_z).normalized()
            var pos=Vec3(-bearing*range_z,25+angle*range_z,17.6-range_z)
            var vein=fbm(bearing*81+along*3,along*20,octaves=4)
            var sidelight=saturate(normal.dot(Vec3(.79,.40,.44)))
            var fissure=saturate(.48+vein*.86+.24*sin(bearing*83+along*6))
            var c=Vec3(97,111,119)*(1-sidelight)+Vec3(224,211,174)*sidelight
            c=c*(.83+.31*fissure)
            var tex_u=bearing*8+along*.9
            var tex_v=along*4.1+angle*5
            if morning:
                tex_u=(u+1)*.5
                tex_v=along
                c=Vec3(232,232,232)
            var k=rock.add_vertex(pos,normal,tex_u,tex_v,rgb(c.x,c.y,c.z))
            if row and col: rock.add_quad(k-352,k-351,k,k-1)
    var summit=rock^.finish()
    summit.double_sided=True
    summit.emissive_color=Vec3(.11,.14,.16)
    summit.emissive_strength=.59
    if morning:
        summit.emissive_texture=material
        summit.emissive_color=Vec3(.68,.64,.55)
        summit.emissive_strength=.70
    add(model,summit^,"Limestone summits beyond the cirque")

def treeline(mut model: NativeModel, texture: Int):
    var m=MeshBuilder(texture=texture,alpha_mode=1,double_sided=True,roughness=1,metallic=0)
    m.mesh.alpha_cutoff=.40
    for i in range(2700):
        var x=142*rnd(i,84)-71
        var z= -90-24*rnd(i,19)
        var y=mountain(x,z,0)
        if y<elevation(x,z) or y>26+2*fbm(x*.09,z*.12) or fbm(x*.09,z*.06)<-.11: continue
        var h=1.9+2.2*rnd(i,74)
        var arm=Vec3(h*.60,0,h*.15*sin(Float32(i)))
        var p=Vec3(x,y-.25,z)
        var top=p+Vec3(0,h,0)
        var u=Float32(i%2)*.5
        var c=rgb(115,129,113)
        var n=Vec3(.16,.9,.26)
        var k=m.add_vertex(p-arm,n,u+.001,.998,c)
        _=m.add_vertex(p+arm,n,u+.499,.998,c)
        _=m.add_vertex(top+arm,n,u+.499,.002,c)
        _=m.add_vertex(top-arm,n,u+.001,.002,c)
        m.add_quad(k,k+1,k+2,k+3)
    var trees=m^.finish()
    trees.emissive_color=Vec3(.05,.07,.082)
    trees.emissive_strength=.64
    add(model,trees^,"Upper treeline")

def terrain_channel(name: String, lower: Float32, upper: Float32) raises -> List[Float32]:
    var im=decode_image_auto(read_bytes(MATERIALS+"mcdonald-"+name+".png"))
    if im.width!=481 or im.height!=240: raise Error("Invalid terrain channel "+name)
    var data=List[Float32](capacity=len(im.pixels))
    for c in im.pixels:
        data.append(lower+(upper-lower)*Float32((c>>8)&65535)/65535)
    return data^

def ridge_window(u: Float32) -> Float32:
    var w=saturate((.79-abs(u))/.40)
    return .80*w*w*(3-2*w)

def crest_angle(u: Float32, heights: Array[Float32, 11]) -> Float32:
    # Authored crest angles seen from the opening camera, in hundredths of the view slope.
    var knots: Array[Float32, 11]=[-1,-.76,-.51,-.31,-.16,-.015,.15,.32,.49,.73,1]
    for i in range(1,11):
        if u<knots[i]:
            var f=saturate((u-knots[i-1])/(knots[i]-knots[i-1]))
            return (heights[i-1]+f*(heights[i]-heights[i-1]))*.01
    return heights[10]*.01

def interlocking_spurs(u: Float32,t: Float32) -> Float32:
    # Each spine crosses the basin at a different depth. Tributaries rake its near face.
    var left: Array[Float32, 11]=[13,9.5,5.5,-1,-5.3,-12,-15,-13,-10,-6,2]
    var right: Array[Float32, 11]=[-4,-6,-8,-10,-10,-8,-4.6,.7,4,9,13]
    var folded: Array[Float32, 11]=[10,8,7.2,5.2,2.8,-2.6,-3.7,-3.2,1,4,8]
    var rear: Array[Float32, 11]=[12,9,7.8,5.4,3.2,2.6,2.1,3.3,7.1,9,13]
    var surface: Float32= -.44
    for band in range(4):
        var b=Float32(band)
        var peak: Float32
        if band==0: peak=crest_angle(u,left)
        elif band==1: peak=crest_angle(u,right)
        elif band==2: peak=crest_angle(u,folded)
        else: peak=crest_angle(u,rear)
        var seed=b*13.17
        var bend=fbm(u*4.3+seed,.65*b,octaves=3)
        var spine=.255+.176*b+(Float32(.09) if band%2==0 else Float32(-.074))*u+.060*bend
        var offset=t-spine
        var across=u+.49*offset+.035*fbm(u*7+seed,t*4,octaves=3)
        var ravine=abs(sin(19*across+seed+1.1*sin(10*across-seed)))
        var fracture=fbm(across*28+seed,t*7.5,octaves=3)
        var prominence=1-.14*b
        peak+=prominence*(.026*bend+.007*fracture-.008*ravine)
        var face=.41+.23*ravine+.08*fracture if offset<0 else Float32(.49)
        surface=max(surface,peak-abs(offset)*face)
    return surface

def survey_height(lateral: Float32,t: Float32,depth: Float32,angle: Float32,relief: Float32,study: Bool,morning: Bool) -> Float32:
    var channel=exp(-lateral*lateral/.082)
    # Lift successive surveyed foothills into aerial perspective along the sightline.
    var distant=saturate((t-.38)*1.8)
    var spur=channel*distant*(.042+.014*sin(26*t+lateral*13)+.010*cos(41*t-lateral*11))
    var y=24+(angle*relief-.010-.060*channel*(1-t)+spur)*depth
    if study:
        # Alternating spurs step into the opening. Keep the surveyed slopes on both flanks.
        var pass_width=.81*exp(-lateral*lateral/.19)
        var fold=cos(21.5*t+lateral*8+1.32*sin(lateral*13+6*t)+.45*cos(lateral*26-5*t))
        var crest=.105*t-.083+(.032-.011*t)*fold+.014*sin(13*lateral+9*t)+.009*cos(27*lateral+4*t)
        if morning:
            var near_spur=exp(-((t-.35)*(t-.35))/.023)
            var cuts=fbm(lateral*12+t*2.1,t*6,octaves=4)
            crest+=near_spur*(.027*cuts+.009*sin(22*lateral+t*8))
            pass_width*=.93
        y=y*(1-pass_width)+(25+depth*crest)*pass_width
        var toe=saturate(t/.22)
        y-=40*(1-toe*toe*(3-2*toe))
    return y

def valley_axis(t: Float32) -> Float32:
    return -1.5+4.1*sin(5.4*t-.45)+1.4*sin(10*t)

def valley_bed(t: Float32) -> Float32:
    return 1.3+3*t+19*t*t

def valley_bottom(x: Float32,t: Float32, width_delta: Float32 = 0) -> Float32:
    # The open shelf narrows towards the headwall and follows a shallow bend.
    var width=27-10*t+2.8*sin(t*8.4)+width_delta*.5
    var cross=x-valley_axis(t)
    # Two low, opposing spurs break up the bend upstream of the broad lower meadow.
    var left=exp(-((t-.58)*(t-.58))/.005)*saturate(.54-cross/35)
    var right=exp(-((t-.73)*(t-.73))/.004)*saturate(.60+cross/33)
    width-=12*left+10*right
    var margin=(abs(cross)-width)/(20+7*t)
    var w=1-saturate(margin)
    var head=saturate((.96-t)/.24)
    return w*w*(3-2*w)*head*head*(3-2*head)

def ridge_heights(angle: List[Float32], relief: Float32, broad: Bool, natural: Bool, recipe: LandscapeRecipe) -> List[Float32]:
    var field=List[Float32](capacity=481*240)
    for row in range(240):
        var t=Float32(row)/239
        var depth=91+65*t
        var toe=saturate(t/.22)
        for col in range(481):
            var u=2.74*Float32(col)/480-1.37
            var y=survey_height(u,t,depth,angle[row*481+col],relief,True,True)
            var weight=ridge_window(u)
            if weight>0:
                var sculpt=25+depth*interlocking_spurs(u,t)-40*(1-toe*toe*(3-2*toe))
                y+=(sculpt-y)*weight
            if broad:
                var x= -u*depth
                var cross=x-valley_axis(t)
                var left_bank=exp(-((t-.53+.0018*cross)*(t-.53+.0018*cross))/.004)
                var right_bank=exp(-((t-.69-.0013*cross)*(t-.69-.0013*cross))/.003)
                var banks=4.8*left_bank*saturate(.44-cross/31)+4.1*right_bank*saturate(.48+cross/29)
                var floodplain=valley_bed(t)+.0018*cross*cross+banks+.60*fbm(x*.10,t*7,octaves=3)
                y-=valley_bottom(x,t,recipe.valley_width_m)*max(Float32(0),y-floodplain)
            if natural:
                var x= -u*depth
                var bench=spruce_bench(x,t)
                var tongue=saturate((24-x)/26)
                y+=bench*(6.2+6.8*tongue+1.9*sin(x*.071)+1.7*fbm(x*.065,t*6,octaves=3)+recipe.ridge_height_m)
                var back=saturate((t-.58)/.31)
                y+=5.8*back*back*(3-2*back)*exp(-u*u/.14)
            field.append(y)
    return field^

def measured_valley(mut model: NativeModel, crowns: Int, cliff: Int, take: Int, study: Bool = False, morning: Bool = False, ridgeline: Bool = False, broad: Bool = False, natural: Bool = False, recipe: LandscapeRecipe = LandscapeRecipe()) raises:
    # Project the survey into the set's depth range while preserving its opening sightlines.
    var angle=terrain_channel("slope",-1,1)
    var meters=terrain_channel("height",500,3500)
    var east=terrain_channel("east",-2,2)
    var forward=terrain_channel("forward",-2,2)
    var ridge=MeshBuilder(texture=(-1 if study else cliff),roughness=1,metallic=0,double_sided=True)
    var forest=MeshBuilder(texture=crowns,alpha_mode=1,double_sided=True,roughness=1,metallic=0)
    forest.mesh.alpha_cutoff=.30
    var relief=.60+.025*Float32(take%5)
    var tree_limit=2210+Float32(take%4)*58
    var ridges=ridge_heights(angle,relief,broad,natural,recipe) if ridgeline else List[Float32]()
    for row in range(240):
        var t=Float32(row)/239
        var depth=91+65*t
        var distance=1050*exp(3.627*t)
        for col in range(481):
            var idx=row*481+col
            var lateral=2.74*Float32(col)/480-1.37
            var x= -lateral*depth
            var weight=ridge_window(lateral) if ridgeline else Float32(0)
            var y=ridges[idx] if ridgeline else survey_height(lateral,t,depth,angle[idx],relief,study,morning)
            var pos=Vec3(x,y,17.6-depth)
            var n=Vec3(east[idx],1,forward[idx]).normalized()
            var fitted=n
            if weight>0:
                var x0=max(0,col-1)
                var x1=min(480,col+1)
                var r0=max(0,row-1)
                var r1=min(239,row+1)
                var dx=Float32(x1-x0)*depth*2.74/480
                var dz=Float32(r1-r0)*65/239
                var slope_x=(ridges[row*481+x1]-ridges[row*481+x0])/dx
                var slope_z=(ridges[r1*481+col]-ridges[r0*481+col])/dz-lateral*slope_x
                fitted=Vec3(.65*slope_x,1,.37*slope_z).normalized()
            var sun=max(Float32(0),n.dot(Vec3(-.74,.42,-.52)))
            var basin=saturate((tree_limit-meters[idx])*.006+(n.y-.83)*2)
            var noise=fbm(lateral*distance*.0017,distance*.0017,octaves=4)
            var meadow=saturate((n.y-.76)*5+.15+noise*.57)
            var base=Vec3(204,198,184)*(1-meadow)+Vec3(173,176,122)*meadow
            base=base*(1-basin)+Vec3(88,110,88)*basin
            var c=base*(.61+.86*sun+.22*noise)
            var aerial=.10+.76*t*t
            c=c*(1-aerial)+Vec3(168,186,196)*aerial
            if study:
                var haze=saturate((t-.13)*1.05)
                var near_color=base*(.48+.64*sun+.27*noise)
                if morning:
                    var woods=saturate((.55-t)*3)*basin
                    near_color=near_color*(1-.29*woods)
                    near_color=Vec3(near_color.x*1.10,near_color.y*.91,near_color.z*.94)
                    var flank=saturate((lateral-.31)*5)*saturate((.99-lateral)*5)
                    var high=saturate((y-30-.95*noise)*.19)
                    var scree_light=flank*high*(.43+.57*sun)*(1-.50*t)
                    near_color=near_color*(1-scree_light)+Vec3(176,149,108)*scree_light
                    haze=saturate((t-.12)*1.34)
                c=near_color*(1-haze)+Vec3(131,153,173)*haze
                n=(n*(1-haze)+Vec3(.10,.90,.34)*haze).normalized()
            if weight>0:
                var light=saturate(fitted.dot(Vec3(-.78,.50,.38)))
                var rock=saturate((.77-fitted.y)*3+.48*noise)
                var stone=Vec3(104,107,100)
                var spruce=Vec3(67,81,70)
                var tint=(spruce*(1-rock)+stone*rock)*(.60+.56*light+.11*noise)
                var air=saturate(.025+.90*t*t*t)
                tint=tint*(1-air)+Vec3(121,147,169)*air
                c=c*(1-weight)+tint*weight
                n=(n*(1-weight)+fitted*weight).normalized()
                basin=max(basin,.72*weight)*(1-weight*saturate((.64-fitted.y)*4))
            if broad:
                var bottom=valley_bottom(x,t,recipe.valley_width_m)
                var patch=saturate(.5+1.7*fbm(x*.115,t*12,octaves=3))
                var ground=Vec3(76+26*patch,88+21*patch,73+12*patch)
                c=c+(ground-c)*(.42*bottom)
                basin*=1-bottom*(.28+.47*patch)
            var stand=spruce_bench(x,t) if natural else Float32(0)
            if natural:
                var timber=Vec3(30,44,38)*(1+.33*noise)
                c=c+(timber-c)*(.95*stand)
                basin=max(basin,stand)
            var k=ridge.add_vertex(pos,n,lateral*distance*.0038,distance*.0032,rgb(c.x,c.y,c.z))
            if row and col: ridge.add_quad(k-482,k-481,k,k-1)
            if row<(155 if natural else 138) and basin>.34 and noise>.045-.32*stand and rnd(idx,93)<basin*(.49+.055*Float32(take%4)+.28*stand):
                var du=(rnd(idx,49)-.5)
                var dv=(rnd(idx,61)-.5)
                if weight>0:
                    # Place the root on the same triangle used by the terrain mesh.
                    var cx=max(Float32(0),min(Float32(480),Float32(col)+du))
                    var rz=max(Float32(0),min(Float32(239),Float32(row)+dv))
                    var ix=min(479,Int(cx))
                    var iz=min(238,Int(rz))
                    var fx=cx-Float32(ix)
                    var fz=rz-Float32(iz)
                    var corner=iz*481+ix
                    var a=ridges[corner]
                    var d=ridges[corner+482]
                    var root=a+(d-a)*min(fx,fz)
                    if fx>fz: root+=(ridges[corner+1]-a)*(fx-fz)
                    else: root+=(ridges[corner+481]-a)*(fz-fx)
                    var distance_z=91+65*rz/239
                    pos=Vec3(-(2.74*cx/480-1.37)*distance_z,root,17.6-distance_z)
                else:
                    var neighbor=angle[min(239,row+1)*481+col]-angle[idx]
                    var sideways=angle[row*481+min(480,col+1)]-angle[idx]
                    pos=pos+Vec3(-du*depth*2.74/480,(neighbor*dv+sideways*du)*relief*depth,-dv*.27)
                var h=min(Float32(2.2),depth*15/distance)*(.60+.80*rnd(idx,51))
                h*=(1+2.12*stand)*recipe.canopy_scale
                var arm=Vec3(.33*h,0,0)
                var top=pos+Vec3(0,h*.86,0)
                var bottom=pos-Vec3(0,h*.14,0)
                var u=Float32(idx%2)*.5
                var tint=(143+60*t+27*rnd(idx,72))*(1-.43*stand)
                var color=rgb(tint*.89,tint,tint*.94)
                var v=forest.add_vertex(bottom-arm,n,u+.002,.995,color)
                _=forest.add_vertex(bottom+arm,n,u+.498,.995,color)
                _=forest.add_vertex(top+arm,n,u+.498,.005,color)
                _=forest.add_vertex(top-arm,n,u+.002,.005,color)
                forest.add_quad(v,v+1,v+2,v+3)
    var terrain=ridge^.finish()
    terrain.emissive_color=Vec3(.045,.060,.072)
    terrain.emissive_strength=.48
    add(model,terrain^,"McDonald valley ridges and glacial cirques")
    add(model,forest^.finish(),"Montane spruce belt")

def sample_map(t: NativeTexture,u: Float32,v: Float32) -> Vec3:
    var px=min(t.width-1,Int((u-floor(u))*Float32(t.width)))
    var py=min(t.height-1,Int((v-floor(v))*Float32(t.height)))
    var c=t.pixels[py*t.width+px]
    return Vec3(Float32((c>>16)&255),Float32((c>>8)&255),Float32(c&255))

def bake_floor(mut model: NativeModel, moss: Int, dirt: Int, cliff: Int, take: Int = -1, close: Bool = False, study: Bool = False) -> Int:
    var t=NativeTexture()
    t.width=2048
    t.height=2048
    t.pixels=List[UInt32](capacity=t.width*t.height)
    for row in range(t.height):
        var z=((Float32(row)+.5)*43.2/Float32(t.height)-15.6) if close else ((Float32(row)+.5)*129.6/Float32(t.height)-102)
        for col in range(t.width):
            var x=((Float32(col)+.5)*34.56/Float32(t.width)-17.28) if close else ((Float32(col)+.5)*138.24/Float32(t.width)-69.12)
            var breakup=.19*sin(3*x+1.7*z)+.13*sin(x*8.6-z*4.3)+.59*sin(x*.74+z*.45)
            var tread=saturate((2.1-abs(x-path_x(z))+breakup)*1.65)
            if study:
                var edge=fbm(x*.86,z*.71,octaves=3)
                tread=saturate((2.05-abs(x-path_x(z))+.81*edge+.38*sin(z*.42))*2.3)
            var scree=saturate((-x-5.2-.24*max(Float32(0),-z)+breakup)*.42)
            var cover=sample_map(model.textures[moss],x*.17,z*.17)
            var track=sample_map(model.textures[dirt],x*.48,z*.48)
            var stone=sample_map(model.textures[cliff],x*.12,z*.15)
            var c=(cover*(1-tread)+track*tread)*(1-scree)+stone*scree
            if take>=0:
                var fine=sample_map(model.textures[dirt],x*1.26+.31,z*1.26)
                var silt=tread*(.64+.14*sin(x*1.4+z*.37))
                c=c*(1-silt)+fine*(silt*.77)
                c=Vec3(c.x*.84,c.y*.85,c.z*.98)
            if study and tread>0:
                var channel=(x-runoff_axis(z))/.32
                var wash=exp(-channel*channel)*tread
                c=c*(1-.38*wash)
            t.pixels.append(rgb(c.x,c.y,c.z))
    model.textures.append(t^)
    return len(model.textures)-1

def floor_mesh(mut model: NativeModel,texture: Int,clay: Bool, close_texture: Int = -1, study: Bool = False):
    var near=MeshBuilder(texture=close_texture,roughness=.95,metallic=0)
    var mesh = MeshBuilder(texture=texture,roughness=.95,metallic=0)
    for row in range(241):
        var z = Float32(row)*.54-102
        for col in range(257):
            var x = Float32(col-128)*.54
            var y = elevation(x,z)
            var n = Vec3(elevation(x-.18,z)-elevation(x+.18,z),.36,elevation(x,z-.18)-elevation(x,z+.18)).normalized()
            if study:
                y=worn_surface(x,z)
                n=Vec3(worn_surface(x-.18,z)-worn_surface(x+.18,z),.36,worn_surface(x,z-.18)-worn_surface(x,z+.18)).normalized()
            var noise = fbm(x*.41,z*.42,octaves=4)
            var track = saturate(2.05-abs(x-path_x(z))+.65*noise)
            var scree = saturate((-x-1.5-max(Float32(0),-z)*.18+1.1*sin(z*.20))*.28)
            var shade = 1-.67*scree
            var fleck = 13*noise+9*sin(x*.78+z*.21)
            var c = rgb((209+28*track+fleck)*shade,(206+24*track+fleck)*shade,(163+57*track+fleck+scree*25)*shade)
            var k = mesh.add_vertex(Vec3(x,y,z),n,(x+69.12)/138.24,(z+102)/129.6,c if not clay else 0xffaaaaaa)
            if close_texture>=0 and row>=160 and col>=96 and col<=160:
                var local=near.add_vertex(Vec3(x,y,z),n,(x+17.28)/34.56,(z+15.6)/43.2,c)
                if row>160 and col>96: near.add_quad(local-66,local-1,local,local-65)
            if row and col and (close_texture<0 or row<=160 or col<=96 or col>160): mesh.add_quad(k-258,k-1,k,k-257)
    add(model,mesh^.finish(),"Downhill trail and shaded shoulder")
    if close_texture>=0: add(model,near^.finish(),"Trailhead high-resolution soil")

def rock_instance(mut model: NativeModel, mesh: Int, name: String, pos: Vec3, scale: Vec3, yaw: Float32):
    var n = NativeNode()
    n.name = name
    n.mesh = mesh
    n.mesh_indices.append(mesh)
    n.translation = pos
    n.rotation = Quat.from_axis_angle(Vec3(0,1,0),yaw)
    n.scale = scale
    model.roots.append(len(model.nodes))
    model.nodes.append(n^)

def crags(mut model: NativeModel,clay: Bool,morning: Bool = False,natural: Bool = False, recipe: LandscapeRecipe = LandscapeRecipe(), mask_path: String = "") raises:
    var scan = load_native_glb(MATERIALS+"boulder.glb")
    if len(scan.meshes)!=1: raise Error("Expected a scanned outcrop")
    var offset = len(model.textures)
    for t in scan.textures: model.textures.append(t.copy())
    var rock = scan.meshes[0].copy()
    rock.texture = -1 if clay else offset+rock.texture
    if rock.normal_orm_texture>=0: rock.normal_orm_texture+=offset
    if rock.orm_texture>=0: rock.orm_texture+=offset
    if rock.occlusion_texture>=0: rock.occlusion_texture+=offset
    if not clay:
        ref diffuse=model.textures[rock.texture]
        for pi in range(len(diffuse.pixels)):
            var pixel=diffuse.pixels[pi]
            var l=.29*Float32((pixel>>16)&255)+.56*Float32((pixel>>8)&255)+.15*Float32(pixel&255)
            diffuse.pixels[pi]=rgb(l*1.07,l*1.035,l*.99)
    var small=simplify_mesh_qem(rock,3200)[0].copy()
    if natural:
        weather_outcrop(rock,recipe.moss_growth_years,recipe.seed,mask_path)
        var lod=retopo_mesh(small,RetopoConfig(target_faces=1800))
        print("Trail stone LOD faces",lod.input_faces,lod.output_faces)
        small=lod.mesh.copy()
    small.texture=rock.texture
    var index = len(model.meshes)
    model.meshes.append(rock^)
    var stone_index=len(model.meshes)
    var trail_stone=small.copy()
    if morning:
        trail_stone.base_color=0xffa9a69e
        for k in range(0,len(trail_stone.colors),4):
            for chan in range(3): trail_stone.colors[k+chan]=UInt8(Float32(trail_stone.colors[k+chan])*.79)
    model.meshes.append(trail_stone^)
    for k in range(0,len(small.colors),4):
        small.colors[k]=UInt8(Float32(small.colors[k])*.31)
        small.colors[k+1]=UInt8(Float32(small.colors[k+1])*.33)
        small.colors[k+2]=UInt8(Float32(small.colors[k+2])*.37)
    small.base_color=0xffb2b7bb
    var shaded_index=len(model.meshes)
    model.meshes.append(small^)
    if natural:
        rock_instance(model,index,"Trailhead left outcrop",Vec3(9.18,elevation(9.18,8)-2.0,8),Vec3(7.2,7.6,5.2),.66)
    else: rock_instance(model,index,"Trailhead left outcrop",Vec3(8.6,elevation(8.6,8)-1.5,8),Vec3(7.2,9.7,4.8),.75)
    var ledge=index
    if morning:
        var face=model.meshes[index].copy()
        face.base_color=0xffafa99b
        model.meshes.append(face^)
        ledge=len(model.meshes)-1
    rock_instance(model,ledge,"Trailhead left ledge",Vec3(9.7,elevation(9.7,-1)-1.4,-1),Vec3(5.3,4.2,4.7),2.1)
    for i in range(28):
        var z = 17-67*rnd(i,67)
        var x = -11.0-.24*max(Float32(0),-z)-14*rnd(i,39)
        var s = 1.3+3.4*rnd(i,41)
        rock_instance(model,shaded_index,"East scree "+String(i),Vec3(x,elevation(x,z)-s*.97,z),Vec3(s*1.3,s*.85,s*1.3),rnd(i,51)*TAU)
    for i in range(20):
        var z = 17-57*rnd(i,64)
        var x = path_x(z)+Float32(2*(i%2)-1)*(2+6*rnd(i,50))
        var s = .25+1.3*rnd(i,40)
        rock_instance(model,stone_index,"Trail stone "+String(i),Vec3(x,elevation(x,z)-s*Float32(.47 if morning else .23),z),Vec3(s*1.45,s*.76,s),rnd(i,6)*TAU)

def grove(mut model: NativeModel, crowns: Int, take: Int = -1, study: Bool = False, morning: Bool = False, broad: Bool = False, natural: Bool = False):
    for layer in range(4):
        var m=MeshBuilder(texture=crowns,alpha_mode=1,double_sided=True,roughness=.98,metallic=0)
        m.mesh.alpha_cutoff=.37
        var trunks=MeshBuilder(roughness=.93,metallic=0)
        var count=5500 if take<0 else 8900+190*(take%5)
        for i in range(count+3700 if morning else count):
            var x=129*rnd(i,12)-65
            var z= -24-78*rnd(i,87)
            var clearing=abs(x+7+4*sin(z*.08))
            if take<0:
                if (z> -70 and clearing<16) or (z> -46 and x<9) or (x< -17 and z> -81): continue
            else:
                if (z> -75 and clearing<17) or (z> -52 and x<8) or (x< -17 and z> -75): continue
            var clump=fbm(x*.064,z*.065,octaves=3)
            if clump< -.08+rnd(i,23)*.29: continue
            if study:
                var gx=(x-17.4-.20*(z+44))/6.2
                var gz=(z+44)/12
                if gx*gx+gz*gz<1+.70*clump: continue
            var bank=saturate(1-abs(z+70-6*sin(x*.09))*.08)
            var group=3 if z< -84 else (2 if bank>.57 else (1 if z< -59 else 0))
            if group!=layer: continue
            var h=(4.0+5.3*rnd(i,62))*(.83+.23*saturate(clump))
            if take>=0: h*=1.05+.20*sin(z*.12+x*.08)+.035*Float32(take%3)
            var lean=Vec3()
            if study:
                var cohort=fbm(x*.095,z*.084,octaves=3)
                h*=.89+.80*cohort+.25*rnd(i,203)
                if cohort<-.08: h*=.45+.26*rnd(i,208)
                lean=Vec3(.08*sin(x*.19)+.055*rnd(i,204),0,.064*sin(z*.23))*h
            if broad:
                # Graduate the canopy into wet clearings behind the settlement.
                var back=saturate((-z-68)/15)
                var width=saturate((31-abs(x-3*sin(z*.086)))/13)
                var stand=saturate(.60+1.45*clump+.24*sin(x*.26-z*.11))
                var opening=back*width
                var belt=1-saturate(abs(z+86+.19*x+2.4*sin(x*.15))/7)
                if rnd(i,227)<opening*(.73-.42*stand)*(1-.89*belt): continue
                h*=1-opening*(.47-.22*stand)*(1-.84*belt)
            if natural:
                var pocket=1-saturate(abs(z+81+.15*x)/23)
                h*=.83+.19*pocket
                lean=lean*.72
            var p=Vec3(x,elevation(x,z)-.14,z)
            var offset=Float32(i%2)*.5
            var shade=Float32(111 if take<0 else 155)+63*rnd(i,7)+Float32(layer)*12
            var c=rgb(shade*.84,shade*.93,shade*.82)
            var under=c
            if take>=0:
                if morning: shade*=.76+.10*rnd(i,251)
                if natural: shade*=.82+.13*saturate(clump+.45)
                c=rgb(shade*.80,shade*.84,shade*.80)
                under=rgb(shade*.44,shade*.55,shade*.57)
            if layer==0:
                var radius=.012*h if morning else Float32(.045)
                trunks.add_cylinder(p,p+Vec3(0,h*.62,0)+lean*.62,radius,.018,segments=5,color=0xff62533e)
            for cross in range(2):
                var a=Float32(cross)*TAU*.25+.39*sin(Float32(i)*1.31)
                var arm=Vec3(cos(a),0,sin(a))*h*Float32(.54 if morning else .44)
                var top=p+Vec3(0,h,0)+lean
                var n=Vec3(.1,.7,1)
                var k=m.add_vertex(p-arm,n,offset+.001,.995,under)
                _=m.add_vertex(p+arm,n,offset+.499,.995,under)
                _=m.add_vertex(top+arm,n,offset+.499,.005,c)
                _=m.add_vertex(top-arm,n,offset+.001,.005,c)
                m.add_quad(k,k+1,k+2,k+3)
        if layer==0: add(model,trunks^.finish(),"Near fir trunks")
        var trees=m^.finish()
        trees.emissive_color=Vec3(.049,.062,.068)
        trees.emissive_strength=Float32(layer)*.33
        add(model,trees^,"Fir canopy depth "+String(layer))

def blade_detail(mut model: NativeModel, take: Int = -1, study: Bool = False, natural: Bool = False):
    var grass = MeshBuilder(double_sided=True,roughness=.98,metallic=0)
    var pebbles = MeshBuilder(roughness=.92,metallic=0)
    for i in range(28500):
        var z = rnd(i,96)*56-34
        var x = rnd(i,35)*42-21
        var p = Vec3(x,elevation(x,z),z)
        var edge = abs(x-path_x(z))
        if study:
            p.y=worn_surface(x,z)
            edge+=.45*fbm(x*.86,z*.71,octaves=3)
        if edge<1.6:
            if i%4==0:
                var r=.015+.065*rnd(i,63)
                pebbles.add_ellipsoid(p,Vec3(r*1.7,r*.63,r),rings=2,segments=5,color=rgb(104,91,73))
            continue
        if x < -9 or rnd(i,46) > .65+.28*sin(z*.7+x*.6): continue
        var h = (.065+.22*rnd(i,32))*saturate(edge-.94)
        if take>=0: h*=.42+.39*rnd(i,49)
        for j in range(5):
            var a = TAU*rnd(i+j,21)
            var dir = Vec3(cos(a),0,sin(a))
            var w = Vec3(-dir.z,0,dir.x)*(.007+.015*rnd(i,j))
            var foot=p+dir*(.09*rnd(i+j,79))
            var tip=foot+dir*h*.51+Vec3(0,h,0)
            var n=Vec3(-dir.x,.8,-dir.z)
            var k=grass.add_vertex(foot-w,n,0,0,0xff504d30)
            _=grass.add_vertex(foot+w,n,1,0,0xff615b36)
            _=grass.add_vertex(tip,n,.5,1,rgb(105+30*rnd(i,j),111+20*rnd(i,j+8),61) if take<0 else rgb(70+25*rnd(i,j),76+17*rnd(i,j+8),58))
            grass.add_tri(k,k+1,k+2)
    if natural:
        # Wind-combed clumps on the lit verge. The seed heads catch the low sun.
        for i in range(5300):
            var z=18-48*rnd(i,219)
            var x=34*rnd(i,207)-17
            var edge=abs(x-path_x(z))
            var clump=fbm(x*.46,z*.40,octaves=3)
            if edge<1.95 or clump<.04 or (x< -9 and clump<.29): continue
            var stem=.11+.27*rnd(i,223)+.10*clump
            var foot=Vec3(x,worn_surface(x,z)-.015,z)
            for j in range(6):
                var a=TAU*rnd(i,j+209)
                var dir=Vec3(cos(a),0,sin(a))
                var side=Vec3(-dir.z,0,dir.x)*(.010+.010*rnd(i,j+236))
                var root=foot+dir*(.08*rnd(i,j+224))
                var h=stem*(.48+.66*rnd(i,j+221))
                var joint=root+dir*.17*h+Vec3(.09*h,h*.62,0)
                var tip=joint+dir*.41*h+Vec3(.16*h,.34*h,0)
                var n=Vec3(-dir.x,.8,-dir.z).normalized()
                var gold=86+46*rnd(i,j+235)
                var k=grass.add_vertex(root-side*.48,n,0,0,rgb(58,58,34))
                _=grass.add_vertex(root+side*.48,n,1,0,rgb(61,61,35))
                _=grass.add_vertex(joint+side,n,1,.62,rgb(gold,gold*.90,gold*.55))
                _=grass.add_vertex(joint-side,n,0,.62,rgb(gold,gold*.90,gold*.55))
                _=grass.add_vertex(tip,n,.5,1,rgb(gold*1.26,gold*1.14,gold*.72))
                grass.add_quad(k,k+1,k+2,k+3)
                grass.add_tri(k+3,k+2,k+4)
    var roots=MeshBuilder(roughness=.96,metallic=0)
    for i in range(24):
        var z=16-40*rnd(i,124)
        var x=path_x(z)+Float32(2*(i%2)-1)*(1.25+.54*rnd(i,125))
        var offset=Vec3(.24+.53*rnd(i,126),0,.08+.28*rnd(i,127))
        var start=Vec3(x,elevation(x,z)+.014,z)
        var middle=start+offset*.48
        middle.y=elevation(middle.x,middle.z)+.04
        var end=start+offset
        end.y=elevation(end.x,end.z)-.015
        roots.add_cylinder(start,middle,.038,.030,segments=6,color=0xff695844)
        roots.add_cylinder(middle,end,.030,.013,segments=6,color=0xff756148)
    add(model,roots^.finish(),"Exposed roots at track edges")
    add(model,grass^.finish(),"Grass along the eroded banks")
    add(model,pebbles^.finish(),"Embedded track gravel")

def gravel_bars(mut model: NativeModel):
    var stones=MeshBuilder(roughness=.94,metallic=0)
    for i in range(4300):
        var z=14-55*rnd(i,352)
        var bar=sin(z*.44)+.5*sin(z*1.11)
        var radius=.018+.056*rnd(i,350)
        var x=runoff_axis(z)+(.18+.32*rnd(i,351))*(2*rnd(i,353)-1)
        if i%8==0:
            x=path_x(z)-.91+.69*(2*rnd(i,355)-1)
            radius=.08+.17*rnd(i,357)
        elif bar+rnd(i,365)<.08: continue
        var y=worn_surface(x,z)-radius*(.22+.19*rnd(i,358))
        var tone=58+54*rnd(i,359)
        stones.add_ellipsoid(Vec3(x,y,z),Vec3(radius*1.42,radius*.58,radius*.84),rings=2,segments=5,color=rgb(tone,tone*.94,tone*.83))
    add(model,stones^.finish(),"Runoff gravel bars and embedded shale")

def fringe_spruces(mut model: NativeModel, needles: Int, crowns: Int):
    # Branches above the trail interrupt the sun arriving from the uphill shoulder.
    var timber=MeshBuilder(roughness=.97,metallic=0)
    var sprays=MeshBuilder(texture=needles,alpha_mode=1,double_sided=True,roughness=1,metallic=0)
    sprays.mesh.alpha_cutoff=.33
    var cores=MeshBuilder(texture=crowns,alpha_mode=1,double_sided=True,roughness=1,metallic=0)
    cores.mesh.alpha_cutoff=.35
    for tree in range(16):
        var x= -8.4-4*rnd(tree,306)
        var z= -9.4-15*Float32(tree%2)-1.6*rnd(tree,307)
        var h=4.8+1.4*rnd(tree,308)
        if tree==1:
            x-=2.1
            h*=.85
        if tree>1:
            var stand=Float32(tree%3)
            x=9.4+stand*4+2.6*rnd(tree,306)
            z= -29-stand*4-6*rnd(tree,307)
            h=1.1+1.85*rnd(tree,308)
        var root=Vec3(x,elevation(x,z)-.09,z)
        var axis=Vec3(.075*sin(Float32(tree)+1),1,.065*cos(Float32(tree)*2))*h
        for cross in range(2):
            var yaw=Float32(cross)*TAU*.25+Float32(tree)*.63
            var arm=Vec3(cos(yaw),0,sin(yaw))*h*.29
            var top=root+axis
            var u=Float32(tree%2)*.5
            var n=Vec3(.1,.7,1)
            var k=cores.add_vertex(root-arm,n,u+.001,.995,0xff87968c)
            _=cores.add_vertex(root+arm,n,u+.499,.995,0xff87968c)
            _=cores.add_vertex(top+arm,n,u+.499,.005,0xffa5b09e)
            _=cores.add_vertex(top-arm,n,u+.001,.005,0xffa5b09e)
            cores.add_quad(k,k+1,k+2,k+3)
        timber.add_cylinder(root,root+axis,.025*h,.009,segments=7,color=0xff645646)
        for tier in range(15):
            var t=.12+.057*Float32(tier)
            var hub=root+axis*t
            for arm in range(7):
                var seed=tree*119+tier*7+arm
                var yaw=Float32(arm)*TAU/7+Float32(tier)*2.32+.32*rnd(seed,318)
                var length=h*(1-t)*(.24+.15*rnd(seed,311))
                var dir=Vec3(cos(yaw),0,sin(yaw))
                var side=Vec3(-dir.z,0,dir.x)
                var tip=hub+dir*length+Vec3(0,-.19*length,0)
                timber.add_cylinder(hub,tip,length*.023,.005,segments=4,color=0xff625744)
                for pair in range(4):
                    var start=hub+(tip-hub)*(.12+.19*Float32(pair))
                    for flank in range(2):
                        var v=dir*.39+side*Float32(2*flank-1)*(.46-.087*Float32(pair))
                        var end=start+v*length+Vec3(0,.14*length,0)
                        var width=dir*length*.18
                        var n=Vec3(.13,.86,.34)
                        var k=sprays.add_vertex(start-width,n,.12,.82,0xff99a292)
                        _=sprays.add_vertex(start+width,n,.63,.82,0xffa4aba0)
                        _=sprays.add_vertex(end+width,n,.63,.30,0xffcad0b6)
                        _=sprays.add_vertex(end-width,n,.12,.30,0xffc2cbae)
                        sprays.add_quad(k,k+1,k+2,k+3)
    add(model,cores^.finish(),"Spruce inner crowns at the trail")
    add(model,timber^.finish(),"Leaning spruce trunks and radial boughs")
    add(model,sprays^.finish(),"Trail sunbreak needle sprays")

def heath(mut model: NativeModel, leaves: Int):
    var herb=MeshBuilder(double_sided=True,metallic=0,roughness=1)
    var brush=MeshBuilder(texture=leaves,alpha_mode=1,double_sided=True,metallic=0,roughness=.98)
    brush.mesh.alpha_cutoff=.27
    for i in range(7300):
        var x=35*(rnd(i,157)-.5)
        var z=20-67*rnd(i,158)
        if abs(x-path_x(z))<2.2 or fbm(x*.20,z*.19,octaves=3)<.04: continue
        var p=Vec3(x,elevation(x,z)-.024,z)
        var h=.055+.15*rnd(i,110)
        var n=Vec3(-.15,.87,.45)
        var color=rgb(209,215,184)
        for j in range(4):
            var a=rnd(i+j,118)*TAU
            var side=Vec3(cos(a),0,sin(a))*h*.73
            var lean=Vec3(-sin(a),0,cos(a))*h*.85
            var top=p+lean+Vec3(0,h*(.75+.4*rnd(i,j)),0)
            var k=brush.add_vertex(p-side,n,.12,.82,color)
            _=brush.add_vertex(p+side,n,.63,.82,color)
            _=brush.add_vertex(top+side,n,.63,.30,color)
            _=brush.add_vertex(top-side,n,.12,.30,color)
            brush.add_quad(k,k+1,k+2,k+3)
        if i%3==0:
            for j in range(4):
                var a=rnd(i,j)*TAU
                var stem=p+Vec3(.12*cos(a),h+.041*rnd(i+j,78),.12*sin(a))
                var r=.012+.018*rnd(i+j,81)
                var c=rgb(171+20*rnd(i,j),142+16*rnd(i,j),72) if i%4 else rgb(162,163,140)
                var k=herb.add_vertex(stem-Vec3(r,0,r*.7),n,0,0,c)
                _=herb.add_vertex(stem+Vec3(r,0,-r*.6),n,0,0,c)
                _=herb.add_vertex(stem+Vec3(.002,r,r),n,0,0,c)
                herb.add_tri(k,k+1,k+2)
    add(model,brush^.finish(),"Juniper sprays and trail heath")
    add(model,herb^.finish(),"Alpine flower heads")

def atlas_face(mut m: MeshBuilder, a: Vec3,b: Vec3,c: Vec3,d: Vec3,u: Float32,v: Float32,tint: UInt32):
    var n=(b-a).cross(c-a).normalized()
    if n.y<0: n= -n
    var k=m.add_vertex(a,n,u+.002,v+.003,tint)
    _=m.add_vertex(b,n,u+.248,v+.003,tint)
    _=m.add_vertex(c,n,u+.248,v+.497,tint)
    _=m.add_vertex(d,n,u+.002,v+.497,tint)
    m.add_quad(k,k+1,k+2,k+3)

def croft_landmark(mut model: NativeModel, atlas: Int, pos: Vec3, barn: Bool):
    var skin=MeshBuilder(texture=atlas,roughness=.96,metallic=0,double_sided=True)
    var m=MeshBuilder(roughness=.94,metallic=0,double_sided=True)
    var width=Float32(1.65 if barn else 1.5)
    var length=Float32(3.8 if barn else 2.1)
    var wall=Float32(1.95 if barn else 2.7)
    var peak=wall+1.5
    var yaw=Float32(1.17 if barn else .24)
    var q=Quat.from_axis_angle(Vec3(0,1,0),yaw)
    var base=pos.y
    for corner in range(4):
        var pt=pos+q.rotate(Vec3(width*Float32(2*(corner%2)-1),0,length*Float32(2*(corner//2)-1)))
        base=min(base,elevation(pt.x,pt.z)-.09)
    var low=base-pos.y
    m.add_beveled_box(Vec3(0,(low+.30)*.5,0),Vec3(width,(.30-low)*.5,length),.03,color=0xff827c6e)
    var coat=UInt32(0xff84715c if barn else 0xffd2c5a9)
    m.add_beveled_box(Vec3(0,(wall+.29)*.5,0),Vec3(width,(wall-.29)*.5,length),.02,color=coat)
    for side in range(2):
        var sign=Float32(2*side-1)
        var front=length*sign
        panel(m,Vec3(-width,wall,front),Vec3(width,wall,front),Vec3(0,peak,front),Vec3(0,peak,front),coat)
        var eave=Vec3(sign*(width+.26),wall-.15,length+.26)
        var back=Vec3(0,0,2*(length+.26))
        var ridge=Vec3(0,peak+.05,length+.26)
        atlas_face(skin,ridge,ridge-back,eave-back,eave,0,.5,UInt32(0xffa59580 if barn else 0xffb8b3a5))
        m.add_cylinder(ridge,eave,.064,.045,segments=6,color=0xff695949)
        if not barn:
            for row in range(11):
                var y=.40+Float32(row)*.265
                var span=width if y<wall else width*(1-(y-wall)/(peak-wall))
                for block in range(7):
                    var x= -.5+Float32(block-2)*.51+.255*Float32(row%2)
                    if abs(x)+.24>span: continue
                    var tone=181+26*rnd(row*7+block,side+73)
                    m.add_beveled_box(Vec3(x,y,front+sign*.009),Vec3(.243,.122,.019),.013,
                                      color=rgb(tone,tone*.973,tone*.88))
            m.add_beveled_box(Vec3(-.35,.81,front+sign*.037),Vec3(.35,.79,.029),.013,color=0xff625344)
            m.add_beveled_box(Vec3(-.35,1.64,front+sign*.043),Vec3(.41,.066,.045),.012,color=0xff968673)
        else:
            var x=sign*(width+.023)
            atlas_face(skin,Vec3(x,wall,-length),Vec3(x,wall,length),Vec3(x,.30,length),Vec3(x,.30,-length),0,0,0xffb8ae99)
            m.add_cylinder(Vec3(x*1.018,.43,-length+.1),Vec3(x*1.018,wall-.08,-1.02),.065,.065,segments=5,color=0xff78634f)
        for j in range(22):
            var z=length*(2*Float32(j)/21-1)
            if barn:
                var c=83+25*rnd(j,side)
                m.add_beveled_box(Vec3(sign*(width+.012),wall*.54,z),Vec3(.018,wall*.45,.026),.003,color=rgb(c,c*.91,c*.78))
        if barn:
            m.add_beveled_box(Vec3(sign*(width+.04),.90,0),Vec3(.035,.89,.91),.018,color=0xff443e37)
        else:
            m.add_beveled_box(Vec3(0,wall+.38,front+sign*.03),Vec3(.24,.31,.04),.016,color=0xff554c40)
            for j in range(2):
                m.add_beveled_box(Vec3(Float32(2*j-1)*.79,1.56,front+sign*.03),Vec3(.26,.38,.04),.015,color=0xff574c40)
    add(model,skin^.finish(),"Weathered barn boards and slate" if barn else "Stone masonry and slate",pos)
    model.nodes[len(model.nodes)-1].rotation=q
    add(model,m^.finish(),"Long weatherboard hay barn" if barn else "Limewashed stone gable",pos)
    model.nodes[len(model.nodes)-1].rotation=q

def village(mut model: NativeModel,atlas: Int,clay: Bool, take: Int = -1, study: Bool = False, morning: Bool = False):
    for i in range(35):
        var col=Float32(i%7)
        var row=Float32(i//7)
        var x=6.0-col*4.42-row*.70+1.25*sin(row*1.87+col*.82)
        var z= -50-row*3.94-col*.94+1.75*rnd(i,3)
        if take>=0:
            z+=2.6*sin(col*.78+row)+1.7*rnd(i,60)
            x+=.92*sin(row*1.4+col*.52)
        var pos=Vec3(x,elevation(x,z)-.17,z)
        if study and (i==0 or i==7 or i==3):
            if i==7: continue
            if i==0:
                pos=Vec3(6.6,elevation(6.6,-46.8),-46.8)
            croft_landmark(model,atlas,pos,i==0)
            continue
        var yaw=(rnd(i,7)-.5)*1.15
        if take>=0: yaw+=.78*sin(row*1.06+.61*col)
        var q=Quat.from_axis_angle(Vec3(0,1,0),yaw)
        var first=len(model.nodes)
        house(model,x,z,i)
        if not clay: chalet_finish(model,atlas,x,z,i)
        var scale=.70+.21*rnd(i,56)
        var proportions=Vec3(1,1,1)
        if take>=0:
            proportions=Vec3(.80+.35*rnd(i,84),.74+.54*rnd(i,21),.76+.53*rnd(i,92))
        for ni in range(first,len(model.nodes)):
            model.nodes[ni].scale=proportions*scale
            model.nodes[ni].translation=pos
            model.nodes[ni].rotation=q
        if not clay:
            if take>=0:
                ref facade=model.meshes[model.nodes[first].mesh]
                for v in range(0,len(facade.colors),4):
                    var amber=Float32(facade.colors[v])
                    var factor=.72+.16*rnd(i,57)
                    facade.colors[v]=UInt8(amber*factor)
                    facade.colors[v+1]=UInt8(Float32(facade.colors[v+1])*(factor+.022))
                    facade.colors[v+2]=UInt8(Float32(facade.colors[v+2])*(factor+.058))
            var footings=MeshBuilder(roughness=.98,metallic=0)
            var w=(1.45+.4*rnd(i,8))*scale
            var d=(1.7+.6*rnd(i,9))*scale
            w*=proportions.x
            d*=proportions.z
            var low=pos.y
            for corner in range(4):
                var pt=q.rotate(Vec3(w*Float32(2*(corner%2)-1),0,d*Float32(2*(corner//2)-1)))+pos
                low=min(low,elevation(pt.x,pt.z))
            var depth=max(Float32(.20),pos.y-low+.14)
            footings.add_beveled_box(Vec3(0,-depth*.48,0),Vec3(w+.04,depth*.52,d+.04),.025,color=0xff766f60)
            add(model,footings^.finish(),"Stone footing "+String(i+1),pos)
            model.nodes[len(model.nodes)-1].rotation=q
            ref roof=model.meshes[model.nodes[first+1].mesh]
            for v in range(0,len(roof.colors),4):
                roof.colors[v]=UInt8(Float32(roof.colors[v])*(.78+.16*rnd(i,89))*Float32(.78 if study else 1.0))
                roof.colors[v+1]=UInt8(Float32(roof.colors[v+1])*(.77+.17*rnd(i,89)))
                roof.colors[v+2]=UInt8(Float32(roof.colors[v+2])*(.75+.17*rnd(i,89)))
            if morning and (i==1 or i==5 or i==11):
                # Retain the tile grain. Give only the sun-facing roof plane a warm bounce.
                var side=1 if q.rotate(Vec3(1,0,0)).dot(Vec3(-.84,0,-.24))>0 else 0
                for v in range(side*16,side*16+16,4):
                    roof.colors[v]=232
                    roof.colors[v+1]=208
                    roof.colors[v+2]=173
                roof.emissive_color=Vec3(.17,.080,.035)
                roof.emissive_texture=roof.texture
                roof.emissive_strength=.32
        if not clay and i%8==2:
            var h=1.75+.45*rnd(i,7)+1.3+.47
            var chimney=pos+Vec3(-.59*cos(yaw)-.51*sin(yaw),h,.59*sin(yaw)-.51*cos(yaw))*scale
            if take>=0:
                chimney=pos+q.rotate(Vec3(-.59*proportions.x,h*proportions.y,-.51*proportions.z))*scale
            var smoke=MeshBuilder(double_sided=True,roughness=1,metallic=0)
            for j in range(380):
                var t=rnd(j,i+91)
                var width=.06+.65*t
                var a=TAU*rnd(j,i+16)
                var radius=width*sqrt(rnd(j,i+11))
                var pt=Vec3(.9*t*t+radius*cos(a),4.3*t,radius*sin(a))
                var size=.012+.007*(1-t)
                var tone=135+42*t
                var c=rgb(tone,tone-2,tone-9)
                var k=smoke.add_vertex(pt-Vec3(size,0,0),Vec3(0,0,1),0,0,c)
                _=smoke.add_vertex(pt+Vec3(size,0,0),Vec3(0,0,1),1,0,c)
                _=smoke.add_vertex(pt+Vec3(0,size*1.7,0),Vec3(0,0,1),.5,1,c)
                smoke.add_tri(k,k+1,k+2)
            add(model,smoke^.finish(),"Smoke "+String(i),chimney)

def crofts(mut model: NativeModel, study: Bool = False):
    var fence=MeshBuilder(roughness=.95,metallic=0)
    var stone=MeshBuilder(roughness=.99,metallic=0)
    for plot in range(12):
        var x=6.3-Float32(plot%4)*7+.72*sin(Float32(plot))
        var z= -44-Float32(plot//4)*7-Float32(plot%4)*.89
        var last=Vec3()
        for j in range(6):
            var px=x-.50*Float32(j)
            var p=Vec3(px,elevation(px,z)-.08,z)
            var top=p+Vec3(.045*rnd(j,plot),.83+.16*rnd(plot,j),.026)
            if plot%3:
                fence.add_cylinder(p,top,.066,.047,segments=6,color=0xff78654e)
                if j:
                    for rail in range(2):
                        var offset=Vec3(0,.32+.31*Float32(rail),.03)
                        fence.add_cylinder(last+offset,p+offset,.043,.037,segments=5,color=0xff927d60)
            else:
                for course in range(2):
                    var c=109+20*rnd(plot+j,course)
                    stone.add_beveled_box(p+Vec3(-.13*Float32(course),.15+.26*Float32(course),0),
                        Vec3(.245,.14,.21+.04*rnd(j,plot)),.055,color=rgb(c,c*.97,c*.88))
            last=p
    add(model,fence^.finish(),"Pasture rails beside the cottages")
    add(model,stone^.finish(),"Dry-stone croft walls")
    var chapel=MeshBuilder(roughness=.92,metallic=0,double_sided=True)
    var x=Float32(-20.4)
    var z=Float32(-50.6)
    var foot=Vec3(x,elevation(x,z)-.13,z)
    if study:
        var low=foot.y
        for corner in range(4):
            low=min(low,elevation(x+.82*Float32(2*(corner%2)-1),z+.80*Float32(2*(corner//2)-1)))
        var footing=foot.y-low+.25
        chapel.add_beveled_box(Vec3(0,-footing*.5,0),Vec3(.68,footing*.5+.06,.65),.035,color=0xff8b8477)
        chapel.add_beveled_box(Vec3(0,1.52,0),Vec3(.65,1.53,.62),.035,color=0xffbcaf96)
        chapel.add_beveled_box(Vec3(0,3.09,0),Vec3(.71,.075,.68),.015,color=0xff877763)
        for pier in range(4):
            chapel.add_beveled_box(Vec3(.53*Float32(2*(pier%2)-1),3.60,.51*Float32(2*(pier//2)-1)),
                                   Vec3(.09,.51,.09),.015,color=0xff695744)
        chapel.add_cylinder(Vec3(0,3.37,0),Vec3(0,3.77,0),.29,.12,segments=12,color=0xff766849)
        chapel.add_beveled_box(Vec3(0,3.95,0),Vec3(.59,.08,.12),.015,color=0xff594d41)
    else:
        chapel.add_beveled_box(Vec3(0,2.05,0),Vec3(.65,2.06,.62),.037,color=0xffa49a84)
        for side in range(4):
            var a=TAU*Float32(side)/4
            var n=Vec3(sin(a),0,cos(a))
            chapel.add_beveled_box(n*.61+Vec3(0,3.58,0),Vec3(.27,.30,.27),.03,color=0xff49463f)
    chapel.add_cylinder(Vec3(0,4.09,0),Vec3(0,5.85,0),1,.025,segments=4,color=0xff5a5c58)
    add(model,chapel^.finish(),"Stone bell tower",foot)
    if study: model.nodes[len(model.nodes)-1].scale=Vec3(1.22,1.38,1.22)

def mist(mut model: NativeModel, broad: Bool, height_delta: Float32 = 0):
    # Empty GLB nodes carry world-space volume centres and radii for the film pass.
    for i in range(14):
        var x=Float32(i%5-2)*17+5*sin(Float32(i)*1.97)
        var z= -53-19*Float32(i//5)-4*rnd(i,71)
        var n=NativeNode()
        n.name="Mist pocket "+String(i)
        n.translation=Vec3(x,elevation(x,z)+4.4+1.1*sin(x*.25),z)
        n.scale=Vec3(8+7*rnd(i,75),1.2+1.7*rnd(i,77),4+2*rnd(i,72))
        model.roots.append(len(model.nodes))
        model.nodes.append(n^)

    if broad:
        # The inversions sit above the tree roots and below the valley shoulders.
        for band in range(4):
            var n=NativeNode()
            var t=Float32(band)*.19+.09
            var offset=Float32(-13) if band==0 else 6*sin(Float32(band)*2)
            n.name="Valley inversion "+String(band+1)
            n.translation=Vec3(valley_axis(t)+offset,valley_bed(t)+1.7+.36*Float32(band)+height_delta,17.6-(91+65*t))
            n.scale=Vec3(23+.9*Float32(band),1.85+.24*Float32(band),7.3)
            model.roots.append(len(model.nodes))
            model.nodes.append(n^)

def cloud_dome(mut model: NativeModel,texture: Int, take: Int = -1, natural: Bool = False):
    var mesh=MeshBuilder(texture=texture,double_sided=True)
    for j in range(24):
        var v=Float32(j)/23
        var lat=(.5-v)*TAU*.5
        for i in range(69):
            var u=Float32(i)/68
            var n=Vec3(cos(lat)*cos(TAU*u),sin(lat),cos(lat)*sin(TAU*u))
            var tu=u-.60
            var tv=min(Float32(.48),v-.16)
            if take>=0:
                tu=(u-.75)*3.10+.26+.034*Float32(take%5)
                tv=min(Float32(.47),(v-.50)*2.20+.42)
            if natural:
                tu=(u-.75)*2.05+.79
                tv=min(Float32(.455),(v-.50)*2.5+.45)
            var k=mesh.add_vertex(n*224,-n,tu,tv)
            if i and j: mesh.add_quad(k-70,k-1,k,k-69)
    var sky=mesh^.finish()
    sky.emissive_color=Vec3(.89,.93,1)
    sky.emissive_texture=texture
    sky.emissive_strength=1.13 if take<0 else .85
    add(model,sky^,"Broken morning cloud")

def main() raises:
    var args=argv()
    if len(args)<2 or len(args)>4: raise Error("Usage: build_overlook OUTPUT.glb [--blockout | --trail-study | --morning-pass | --ridgeline | --valley-floor | --natural-light | --landscape RECIPE.json | --cinematic 0..9]")
    var custom=len(args)==4 and args[2]=="--landscape"
    var recipe=LandscapeRecipe()
    var mask_path=String()
    if custom:
        recipe=read_landscape(args[3])
        mask_path=args[1]+".moss"
    var natural=custom or (len(args)==3 and args[2]=="--natural-light")
    var broad=natural or (len(args)==3 and args[2]=="--valley-floor")
    var ridgeline=broad or (len(args)==3 and args[2]=="--ridgeline")
    var morning=ridgeline or (len(args)==3 and args[2]=="--morning-pass")
    var study=morning or (len(args)==3 and args[2]=="--trail-study")
    var clay=len(args)==3 and not study
    if clay and args[2]!="--blockout": raise Error("Unknown option")
    var take=6 if study else -1
    if len(args)==4 and not custom:
        if args[2]!="--cinematic" or args[3].byte_length()!=1 or args[3]<"0" or args[3]>"9": raise Error("Expected --cinematic 0..9")
        take=Int(atol(args[3]))
    var model=NativeModel()
    var soil=tex(model,MATERIALS+"alpine-ground.jpg") if not clay and take<0 else -1
    var atlas=tex(model,MAPS+"joinery.jpg") if not clay else -1
    var cliff=tex(model,MATERIALS+"rock_face_03.jpg") if not clay else -1
    if not clay:
        ref stone=model.textures[cliff]
        for i in range(len(stone.pixels)):
            var pixel=stone.pixels[i]
            var l=.26*Float32((pixel>>16)&255)+.59*Float32((pixel>>8)&255)+.15*Float32(pixel&255)
            stone.pixels[i]=rgb(l*1.03+8,l*1.04+8,l*1.05+9)
    var floor_map= -1
    var hero_map= -1
    if take>=0:
        var paints=NativeModel()
        var moss=tex(paints,MATERIALS+"alpine-ground.jpg")
        var dirt=tex(paints,MATERIALS+"brown_mud_rocks_01.jpg")
        var rock=len(paints.textures)
        paints.textures.append(model.textures[cliff].copy())
        _=bake_floor(paints,moss,dirt,rock,take,False,study)
        floor_map=len(model.textures)
        model.textures.append(paints.textures.pop())
        _=bake_floor(paints,moss,dirt,rock,take,True,study)
        hero_map=len(model.textures)
        model.textures.append(paints.textures.pop())
    elif not clay:
        var dirt=tex(model,MATERIALS+"brown_mud_rocks_01.jpg")
        floor_map=bake_floor(model,soil,dirt,cliff)
    floor_mesh(model,floor_map,clay,hero_map,study)
    if take<0:
        slopes(model,cliff,clay)
        distant_pass(model,clay)
    crags(model,clay,morning,natural,recipe,mask_path)
    village(model,atlas,clay,take,study,morning)
    if not clay:
        cloud_dome(model,tex(model,MATERIALS+"high-clouds.jpg"),take,natural)
        var crowns=tex(model,MATERIALS+("fir-crowns.png" if take<0 else "spruce-whorls.png"))
        grove(model,crowns,take,study,morning,broad,natural)
        if take<0:
            treeline(model,crowns)
        else:
            measured_valley(model,crowns,cliff,take,study,morning,ridgeline,broad,natural,recipe)
            alpine_summits(model,cliff,take,morning,natural)
            var needles=tex(model,MATERIALS+"fir-twigs.png")
            heath(model,needles)
            crofts(model,study)
            if study:
                gravel_bars(model)
                fringe_spruces(model,needles,crowns)
        blade_detail(model,take,study,natural)
        mist(model,broad,recipe.mist_height_m)
    if not write_native_glb(args[1],model): raise Error("Cannot write overlook GLB")
