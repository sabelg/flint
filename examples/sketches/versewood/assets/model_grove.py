"""Build the editable fox and foxgloves, then export seven single-draw game meshes.

Run Blender in background mode with --python model_grove.py. The fox faces Flint
+Z. Coordinate triples below are in Flint's Y-up coordinate system. Origins at
the shoulders, hips and base of the brush act as the runtime's animation pivots.
"""
from math import cos, sin, pi
from pathlib import Path
import random

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
rng = random.Random(317)
TAU = 2 * pi

OCHRE = (0.91, 0.39, 0.14)
GINGER = (0.96, 0.52, 0.20)
GOLD = (1.0, 0.71, 0.32)
CHESTNUT = (0.65, 0.23, 0.13)
MILK = (1.0, 0.91, 0.71)
BISCUIT = (0.95, 0.73, 0.49)
INK = (0.20, 0.15, 0.16)
BROWN = (0.38, 0.22, 0.19)
BLACK = (0.10, 0.10, 0.14)

def blend(a, b, t):
    return tuple(x*(1-t)+y*t for x,y in zip(a,b))

def flint(v):
    return (v[0], -v[2], v[1])

def tint(c):
    f = rng.uniform(.966, 1.025)
    return tuple(min(1,k*f) for k in c)

def pigment():
    m = bpy.data.materials.new('Pigment • brushed gouache')
    m.use_nodes=True
    attr=m.node_tree.nodes.new('ShaderNodeVertexColor'); attr.layer_name='Coat'
    node=m.node_tree.nodes.get('Principled BSDF')
    node.inputs['Roughness'].default_value=.86
    m.node_tree.links.new(attr.outputs['Color'],node.inputs['Base Color'])
    return m

MATERIAL=pigment()

class Part:
    def __init__(self,name,pivot=(0,0,0)):
        self.pivot=Vector(pivot)
        self.name=name
        self.collection=bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(self.collection)
        self.pieces=[]
    def surface(self,name,vertices,faces,colors,smooth=False):
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata([flint(Vector(v)-self.pivot) for v in vertices],[],faces)
        mesh.materials.append(MATERIAL)
        mesh.update()
        attr=mesh.color_attributes.new(name='Coat',type='BYTE_COLOR',domain='CORNER')
        for poly,c in zip(mesh.polygons,colors):
            poly.use_smooth=smooth
            c=tint(c)
            for n in poly.loop_indices: attr.data[n].color=(*c,1)
        obj=bpy.data.objects.new(name,mesh);self.collection.objects.link(obj)
        obj.location=flint(self.pivot)
        self.pieces.append(obj)

    def loft(self,name,rings,color,segs=16,phase=0,smooth=False):
        # Elliptical sections run back to front; each has center and X/Y radius.
        vs=[];faces=[];cs=[]
        for x,y,z,w,h in rings:
            for j in range(segs):
                a=(j+phase)*TAU/segs
                vs.append((x+w*cos(a),y+h*sin(a),z))
        for i in range(len(rings)-1):
            for j in range(segs):
                k=(j+1)%segs;d=i*segs
                faces.append((d+j,d+k,d+k+segs,d+j+segs))
                a=(j+.5+phase)*TAU/segs
                cs.append(color(i,a) if callable(color) else color)
        faces += [tuple(range(segs-1,-1,-1)),tuple((len(rings)-1)*segs+k for k in range(segs))]
        cs += [cs[0],cs[-1]]
        self.surface(name,vs,faces,cs,smooth)
    def ellipsoid(self,name,p,sz,col,steps=6,segs=10):
        rings=[]
        for i in range(steps+1):
            a=-pi/2+pi*i/steps
            rings.append((p[0],p[1],p[2]+sz[2]*sin(a),max(.0001,sz[0]*cos(a)),max(.0001,sz[1]*cos(a))))
        self.loft(name,rings,col,segs=segs,smooth=True)

    def stem(self,name,sections,col,segs=9):
        vs=[];faces=[];cs=[]
        points=[Vector(r[:3]) for r in sections]
        for i,(*_,r) in enumerate(sections):
            tang=(points[min(i+1,len(points)-1)]-points[max(i-1,0)]).normalized()
            axis=Vector((1,0,0)) if abs(tang.x)<.85 else Vector((0,0,1))
            u=tang.cross(axis).normalized();v=tang.cross(u)
            for j in range(segs):
                a=j*TAU/segs
                vs.append(points[i]+r*(cos(a)*u+sin(a)*v))
        for i in range(len(points)-1):
            for j in range(segs):
                k=(j+1)%segs;d=i*segs
                faces.append((d+j,d+k,d+k+segs,d+j+segs))
                cs.append(col(i,j) if callable(col) else col)
        faces += [tuple(range(segs-1,-1,-1)),tuple((len(sections)-1)*segs+k for k in range(segs))]
        self.surface(name,vs,faces,[*cs,cs[0],cs[-1]],True)
    def leaf(self,name,base,tip,width,normal,top,bottom=None):
        # A folded pointed blade with a convex midrib; also used for guard hairs.
        b,e,w,n=map(Vector,(base,tip,width,normal));d=e-b
        vs=[b,b+d*.23+w,b+d*.68+w*.52,e,b+d*.68-w*.52,b+d*.23-w,b+d*.41+n]
        fs=[(i,(i+1)%6,6) for i in range(6)]
        self.surface(name,vs,fs,[top,top,top,bottom or top,bottom or top,bottom or top])

def fox():
    body=Part('Fox coat')
    trunk=[(0,.88,-.88,.085,.13),(0,.86,-.72,.265,.29),(0,.85,-.51,.315,.346),(0,.83,-.22,.30,.342),
           (0,.81,.04,.26,.30),(0,.86,.29,.294,.365),(0,.94,.48,.277,.34),(0,1.06,.60,.208,.265)]
    def coat(i,a):
        value=sin(a)
        base=blend(OCHRE,GINGER,.46-.28*value)
        if value<-.36: return blend(base,BISCUIT,min(.92,(-.36-value)*1.78))
        if value>.35 and i<5: return blend(base,CHESTNUT,(value-.35)*.47)
        return base
    body.loft('Russet flank and saddle',trunk,coat,24,smooth=True)
    # A bib with a scalloped, tapered edge extends down between the forelegs.
    body.loft('Buttercream breast ruff',[(0,.89,.35,.18,.29),(0,.94,.45,.294,.35),(0,.934,.55,.257,.355),
               (0,.96,.65,.22,.289),(0,1.0,.72,.12,.19)],lambda i,a: blend(BISCUIT,MILK,.45+.4*max(0,sin(a))),20)
    head=[(0,1.26,.35,.13,.16),(0,1.27,.45,.272,.225),(0,1.29,.55,.309,.25),
          (0,1.255,.67,.284,.232),(0,1.22,.77,.238,.189),(0,1.16,.89,.163,.116),
          (0,1.145,1.03,.093,.072),(0,1.145,1.085,.051,.049)]
    body.loft('Tapered head and whisker pads',head,lambda i,a:
              (MILK if sin(a)<(-.18 if i>=3 else -.5) else GINGER if sin(a)>.47 else OCHRE),24,smooth=True)
    body.ellipsoid('Velvet nose leather',(0,1.163,1.067),(.079,.055,.056),BLACK)
    for side in (-1,1):
        def mirror(pts): return [(side*x,y,z) for x,y,z in pts]
        vs=mirror([(.073,1.43,.626),(.32,1.37,.564),(.31,1.85,.435),(.21,1.48,.395),(.225,1.55,.57)])
        ears=[(0,1,4),(1,2,4),(2,0,4),(0,2,3),(2,1,3),(1,0,3)]
        body.surface('Dark-backed pointed ear',vs,ears,[GINGER,CHESTNUT,INK,INK,INK,OCHRE])
        body.surface('Silk inner ear',mirror([(.132,1.460,.625),(.276,1.453,.588),(.288,1.727,.492),(.224,1.534,.589)]),
                     [(0,1,3),(1,2,3),(2,0,3)],[MILK,(.59,.32,.33),(.85,.56,.48)])
        eye=Vector((side*.213,1.299,.753))
        body.ellipsoid('Kohl almond eye',eye,(.047,.046,.048),INK)
        body.ellipsoid('Amber iris',eye+Vector((side*.022,.003,.027)),(.031,.033,.027),(.99,.72,.33))
        body.ellipsoid('Dark vertical pupil',eye+Vector((side*.035,.003,.041)),(.013,.025,.012),BLACK)
        body.ellipsoid('Catchlight',eye+Vector((side*.037,.018,.046)),(.009,.011,.009),MILK)
        # Cream sweep from whisker pads towards the cheek fringe.
        for k in range(6):
            t=k/5
            body.leaf('Pale whisker fringe',(side*(.158+.09*t),1.126+.15*t,.87-.19*t),
                      (side*(.32+.053*sin(t*pi)),1.08+.16*t,.49-.10*t),(.001,.034,.018),
                      (side*.027,.007,0),blend(MILK,BISCUIT,.32*t))
        for k in range(4):
            body.leaf('Copper cheek tuft',(side*.243,1.23+.041*k,.66-.022*k),
                      (side*(.36+.014*(3-k)),1.17+.047*k,.42-.022*k),(.007,.032,.014),
                      (side*.035,.004,0),blend(GINGER,OCHRE,.21*k))
        for k in range(10):
            z=-.64+k*.123
            x=.28-.029*cos((z-.1)*5)
            y=.91+.034*sin(k*1.66)
            body.leaf('Flank brushstroke',(side*x,y,z),(side*(x*.98),y-.09,z-.095),
                      (.002,.009,.010),(side*.023,.002,0),blend(GINGER,OCHRE,.31))
        for k in range(5):
            t=k/4
            body.leaf('Neck ruff',(side*(.17+.08*t),1.085+.06*t,.55-.08*t),
                      (side*(.19+.10*t),.72+.035*t,.48-.10*t),(.035,.005,.014),
                      (side*.024,0,.014),blend(BISCUIT,MILK,.5))
    # The brush gets its own root for idle sway and gait follow-through.
    tail=Part('Fox brush',(0,.90,-.73))
    tail_sections=[(.30,.79,-2.13,.004,.007),(.292,.77,-2.04,.097,.127),(.27,.733,-1.92,.155,.192),
                   (.23,.688,-1.76,.198,.24),(.18,.648,-1.56,.224,.258),(.13,.665,-1.38,.217,.24),
                   (.078,.709,-1.19,.162,.185),(.035,.805,-.99,.114,.129),(0,.90,-.73,.078,.08)]
    def tailcoat(i,a):
        if i<3 or (i==3 and sin(5*a+.7)>.48): return MILK if sin(a)>-.25 else blend(MILK,BISCUIT,.46)
        return blend(CHESTNUT,GINGER,.42+.25*sin(a)+.12*cos(a*7))
    tail.loft('White-tipped brush',tail_sections,tailcoat,24,smooth=True)
    for k in range(25):
        z=rng.uniform(-1.75,-1.27)
        j=next((i for i in range(len(tail_sections)-1) if tail_sections[i][2]<=z<tail_sections[i+1][2]),4)
        v,w=tail_sections[j:j+2]
        t=(z-v[2])/(w[2]-v[2])
        x,y,_,rx,ry=[a+(b-a)*t for a,b in zip(v,w)]
        a=rng.uniform(0,pi)
        p=Vector((x+rx*cos(a),y+ry*sin(a),z))
        n=Vector((cos(a),sin(a),0))
        tail.leaf('Brush guard hair',p,p+Vector((.03,-.005,-.18)),(-.015*sin(a),.015*cos(a),0),n*.018,
                  blend(OCHRE,GOLD,.40))
    parts=[body,tail]
    for leg in range(4):
        front=leg<2;side=1 if leg%2 else -1
        z=.38 if front else -.61
        x=side*.181
        h=.77 if front else .80
        limb=Part(('Fore' if front else 'Hind')+(' right' if side>0 else ' left'),(x,h,z))
        if front:
            points=[(x,h+.09,z-.01,.119),(x,h-.13,z-.01,.112),(x,.47,z-.085,.078),(x,.325,z-.06,.066),
                    (x,.15,z-.018,.052),(x,.10,z+.019,.053)]
        else:
            points=[(x,.89,z+.01,.151),(x,.69,z+.074,.153),(x,.51,z+.153,.101),(x,.327,z-.049,.070),
                    (x,.235,z-.084,.062),(x,.105,z-.053,.052)]
        limb.stem('Muscle, hock and charcoal sock',points,lambda i,j: GINGER if i==0 else OCHRE if i==1 else BROWN if i==2 else INK,14)
        paz=points[-1][2]+.046
        limb.ellipsoid('Paw',(x,.071,paz),(.068,.060,.111),INK)
        for j in range(3):
            limb.ellipsoid('Toe',(x+(j-1)*.035,.058,paz+.063),(.028,.028,.042),BROWN)
        parts.append(limb)
    return parts

def plant_patch():
    p=Part('Foxgloves')
    purple=(.72,.45,.77); light=(.96,.76,.88); dark=(.43,.25,.53)
    for i in range(6):
        x,z=rng.uniform(-.56,.56),rng.uniform(-.35,.35)
        h=rng.uniform(.72,1.30); phase=rng.uniform(0,TAU)
        def stalk(t):return Vector((x+.12*t*t,h*t,z+.08*t*t))
        p.stem('Flower stalk',[(*stalk(t),.018*(1.01-t*.75)) for t in [0,.4,.7,1]],(.30,.47,.30),7)
        for k in range(8):
            a=phase+k*2.399
            t=k/11
            b=stalk(t);size=.35*(1-t)
            p.leaf('Lanceolate leaf',b,b+Vector((size*cos(a),.18,size*sin(a))),(-.065*sin(a),0,.065*cos(a)),(0,.05,0),(.46,.60,.40),(.37,.53,.39))
        for k in range(9):
            t=.43+k*.066;a=phase+2.399*k
            b=stalk(t);u=Vector((cos(a),0,sin(a)));s=1.0-k*.063
            c=b+u*.095*s
            p.stem('Pendant bell', [(*b,.018*s),(*(c+Vector((0,.026,0))),.051*s),
                       (*(c+Vector((0,-.053*s,0))+u*.025*s),.045*s),(*(c+Vector((0,-.098*s,0))+u*.033*s),.057*s)],
                       lambda n,j: dark if n==0 else purple if n==1 else light,10)
            p.ellipsoid('Throat',c+Vector((0,-.10*s,0))+u*.034*s,(.041*s,.013*s,.041*s),dark,steps=3,segs=8)
    return p

def arrange_workbench(parts):
    # Arrange the botanical study beside the actor only in the editable source.
    for piece in parts[-1].pieces:
        piece.location += Vector((-1.80, -.85, 0))
    studio=bpy.data.collections.new('Studio • render only')
    bpy.context.scene.collection.children.link(studio)
    def add(name,data):
        ob=bpy.data.objects.new(name,data)
        studio.objects.link(ob)
        return ob
    def point(ob,origin):
        ob.rotation_euler=(Vector(origin)-ob.location).to_track_quat('-Z','Y').to_euler()
    camera=add('Grove study camera',bpy.data.cameras.new('Portrait lens'))
    camera.location=(4.85,-3.85,2.55)
    point(camera,(-.12,.26,.81))
    camera.data.type='ORTHO'
    camera.data.ortho_scale=4.45
    scene=bpy.context.scene
    scene.camera=camera
    scene.render.engine='CYCLES'
    scene.cycles.samples=20
    scene.render.resolution_x=1000
    scene.render.resolution_y=680
    scene.render.resolution_percentage=100
    world=bpy.data.worlds.new('Soft skylight')
    world.use_nodes=True
    world.node_tree.nodes['Background'].inputs[0].default_value=(.79,.86,.84,1)
    world.node_tree.nodes['Background'].inputs[1].default_value=.55
    scene.world=world
    for name,location,energy,size in [('Window',(2,-3,5),340,4),('Soft rim',(-4,2,3.2),260,3)]:
        light=add(name,bpy.data.lights.new(name,'AREA'))
        light.location=location
        light.data.energy=energy
        light.data.shape='DISK'
        light.data.size=size
        point(light,(0,0,.65))
    mesh=bpy.data.meshes.new('Backdrop')
    mesh.from_pydata([(-100,-100,-.003),(100,-100,-.003),(100,100,-.003),(-100,100,-.003)],[],[(0,1,2,3)])
    backdrop=add('Sage paper',mesh)
    paper=bpy.data.materials.new('Sage ground'); paper.use_nodes=True
    paper.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value=(.23,.34,.27,1)
    backdrop.data.materials.append(paper)
    for ob in studio.objects: ob.hide_set(True)
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            view=area.spaces.active
            view.shading.color_type='VERTEX'
            view.overlay.show_floor=False
            view.overlay.show_axis_x=False
            view.overlay.show_axis_y=False
            view.region_3d.view_location=(-.12,.26,.81)
            view.region_3d.view_rotation=camera.rotation_euler.to_quaternion()
            view.region_3d.view_distance=4.8

def export(parts):
    # Each Blender collection remains an editable assembly in the source. A joined
    # temporary copy uses a single draw in the game; its pivot is held in Mojo.
    arrange_workbench(parts)
    # The Flint vertex buffer stores sRGB colors. Decode the same painted pigment
    # for the linear Cycles studio lights, then export the untouched vertex data.
    shader=MATERIAL.node_tree.nodes.get('Principled BSDF')
    attr=next(n for n in MATERIAL.node_tree.nodes if n.type=='VERTEX_COLOR')
    gamma=MATERIAL.node_tree.nodes.new('ShaderNodeGamma')
    gamma.inputs['Gamma'].default_value=2.2
    MATERIAL.node_tree.links.new(attr.outputs['Color'],gamma.inputs['Color'])
    MATERIAL.node_tree.links.new(gamma.outputs['Color'],shader.inputs['Base Color'])
    path=OUT/'grove-studies.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path),compress=True)
    MATERIAL.node_tree.links.new(attr.outputs['Color'],shader.inputs['Base Color'])
    for ix,part in enumerate(parts):
        bpy.ops.object.select_all(action='DESELECT')
        for ob in part.pieces: ob.select_set(True)
        bpy.context.view_layer.objects.active=part.pieces[0]
        bpy.ops.object.join()
        ob=bpy.context.object
        ob.location=(0,0,0)
        ob.name=part.name
        bpy.ops.export_scene.gltf(filepath=str(OUT/(('fox-'+str(ix)) if ix<6 else 'foxgloves'))+'.glb',
                                  export_format='GLB',use_selection=True,export_vertex_color='MATERIAL',
                                  export_animations=False,export_yup=True)
export(fox()+[plant_patch()])
