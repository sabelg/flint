"""Rebuild the Sunprint Atrium. Run blender -b -P author.py, from any directory."""
import math
from pathlib import Path
import random
import sys
import tempfile

import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(OUT))
from pigments import bake

RNG=random.Random(119014)
V=Vector
UP=V((0,1,0))
TAU=math.tau
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
scratch=tempfile.TemporaryDirectory(prefix='flint-sunprint-')
work=Path(scratch.name)
bake(work)

def p(x,y,z): return V((x,y,z))
def blender(v): return [v[0],-v[2],v[1]]
def channel(c):
    c=c/255
    return c/12.92 if c<.04045 else ((c+.055)/1.055)**2.4
def hexcolor(c):
    return tuple(channel(int(c[n:n+2],16)) for n in (0,2,4))+(1,)
def surface(name,hex='ffffff',texture=None,metallic=0.0,rough=.72,emission=0.0,paint=False):
    mat=bpy.data.materials.new(name)
    mat.use_nodes=True
    mat.use_backface_culling=False
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Base Color'].default_value=hexcolor(hex)
    bs.inputs['Metallic'].default_value=metallic
    bs.inputs['Roughness'].default_value=rough
    bs.inputs['Emission Strength'].default_value=emission
    if paint:
        node=mat.node_tree.nodes.new('ShaderNodeVertexColor')
        node.layer_name='Mineral pigments'
        mat.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
    if texture:
        # Pack JPEGs directly in both outputs. Intermediate pigment maps are disposable.
        img=bpy.data.images.load(str(work/(texture+'.png')))
        if not len(img.pixels): raise ValueError('Unable to decode '+texture)
        img.filepath_raw=str(work/(texture+'.jpg'))
        img.file_format='JPEG';img.save()
        bpy.data.images.remove(img)
        img=bpy.data.images.load(str(work/(texture+'.jpg')));img.pack()
        node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=img
        mat.node_tree.links.new(node.outputs['Color'],bs.inputs['Base Color'])
        if emission:mat.node_tree.links.new(node.outputs['Color'],bs.inputs['Emission Color'])
    return mat
SKY=surface('01 • silver-gelatin evening',texture='sky',emission=.88)
SALT=surface('02 • cracked evaporite',texture='salt')
PATINA=surface('03 • flaking copper enamel',texture='copper',metallic=.32,rough=.55)
PAINT=surface('04 • mineral pigments and stone',paint=True)
PRINT=surface('05 • iron-citrate botanical impressions',texture='plates',rough=.75,emission=.09)
GLASS=surface('06 • rippled selenium glass',texture='glass',metallic=.06,rough=.35,emission=.26)
GILT=surface('07 • gilt copper filigree','d0a16a',metallic=.36,rough=.45)
DARK=surface('08 • aged iron','344647',metallic=.24)
DYE=surface('09 • carmine ribbons',paint=True,rough=.8)
MATS=[SKY,SALT,PATINA,PAINT,PRINT,GLASS,GILT,DARK,DYE]

class Section:
    def __init__(self,name):
        self.name=name;self.coords=[];self.faces=[];self.slots=[];self.uv=[];self.colors=[]
    def face(self,pts,mat,color='ffffff',uv=None):
        first=len(self.coords)
        self.coords.extend(blender(q) for q in pts)
        self.faces.append(tuple(range(first,first+len(pts))))
        self.slots.append(MATS.index(mat))
        self.colors.append(hexcolor(color))
        self.uv.extend(uv if uv is not None else [(q[0]*.9+q[1]*.27,q[2]*.75+q[1]*.91) for q in pts])
    def tube(self,pts,radii,mat,color='ffffff',n=8):
        pts=list(map(V,pts))
        rings=[]
        for i,v in enumerate(pts):
            a=(pts[min(i+1,len(pts)-1)]-pts[max(0,i-1)]).normalized()
            guide=p(0,0,1) if abs(a.z)<.85 else UP
            u=a.cross(guide).normalized();w=a.cross(u)
            rings.append([v+(u*math.cos(j*TAU/n)+w*math.sin(j*TAU/n))*radii[i] for j in range(n)])
        for i,(a,b) in enumerate(zip(rings,rings[1:])):
            for j in range(n):
                k=(j+1)%n
                self.face([a[j],a[k],b[k],b[j]],mat,color,[(j/n,i*.34),(k/n if k else 1,i*.34),(k/n if k else 1,(i+1)*.34),(j/n,(i+1)*.34)])
        self.face(rings[0][::-1],mat,color);self.face(rings[-1],mat,color)
    def bar(self,a,b,r,mat,color='ffffff',n=6): self.tube([a,b],[r,r],mat,color,n)
    def box(self,origin,dx,dy,dz,mat,col='ffffff'):
        a=[origin-dx-dy-dz,origin+dx-dy-dz,origin+dx+dy-dz,origin-dx+dy-dz]
        b=[q+2*dz for q in a]
        self.face(a[::-1],mat,col);self.face(b,mat,col)
        for i in range(4):
            j=(i+1)%4;self.face([a[i],a[j],b[j],b[i]],mat,col)
    def finish(self):
        d=bpy.data.meshes.new(self.name);d.from_pydata(self.coords,[],self.faces);d.update()
        obj=bpy.data.objects.new(self.name,d);bpy.context.collection.objects.link(obj)
        for mat in MATS:d.materials.append(mat)
        tex=d.uv_layers.new(name='Contact exposure')
        colors=d.color_attributes.new(name='Mineral pigments',type='FLOAT_COLOR',domain='CORNER')
        index=0
        for f,mat,color in zip(d.polygons,self.slots,self.colors):
            f.material_index=mat
            for j in f.loop_indices:
                tex.data[j].uv=self.uv[index];colors.data[j].color=color;index+=1
        return obj

def horizon():
    sky=Section('01  /  Painted sunset cyclorama')
    # A wide arc covers the moving camera and carries the atmospheric mountain matte.
    N=64
    for i in range(N):
        a=-1.54+i*3.08/N;b=-1.54+(i+1)*3.08/N
        def point(t,h):return p(81*math.sin(t),h,8-81*math.cos(t))
        sky.face([point(a,-12),point(b,-12),point(b,38),point(a,38)],SKY,uv=[(i/N,0),((i+1)/N,0),((i+1)/N,1),(i/N,1)])
    sky.finish()

def salt_pan():
    sec=Section('03  /  Salt pan and central emulsion dial')
    sec.face([p(-70,-.065,18),p(70,-.065,18),p(70,-.065,-68),p(-70,-.065,-68)],SALT,uv=[(-1.3,1),(2.3,1),(2.3,-.458),(-1.3,-.458)])
    def polar(a,r,y):return p(r*math.cos(a),y,-1.2+r*math.sin(a))
    for j,(radius,width) in enumerate([(3.72,.025),(3.91,.04),(4.1,.016),(5.87,.025),(6,.055),(6.11,.022)]):
        for i in range(128):
            if (i+13*j)%43 in [6,7]:continue
            a=i*TAU/128;b=(i+1)*TAU/128
            sec.face([polar(a,radius,-.052),polar(b,radius,-.052),polar(b,radius+width,-.052),polar(a,radius+width,-.052)], PAINT,'bd9d70' if j%3 else '9b9987')
    for i in range(144):
        a=TAU*i/144;width=.0014 if i%6 else .003
        end=5.63 if i%6 else 5.47
        sec.face([polar(a-width,end,-.048),polar(a+width,end,-.048),polar(a+width,5.83,-.048),polar(a-width,5.83,-.048)],PAINT,'9d927a')
    sec.finish()

def ribpoint(t,z,off=0,side=0):
    half=6.6
    return p(math.cos(t)*(half+off),1.05+math.sin(t)*(7.7+off),z+side)

def architecture():
    rows=[3.6,-.9,-5.4,-9.9,-14.4,-18.9]
    for k,z in enumerate(rows):
        arch=Section(f'04.{k+1}  /  Verdigris lancet arch')
        for sign in [-1,1]:
            c=p(sign*6.6,.09,z)
            for h,r,mat,col in [(.09,.63,PAINT,'a39e86'),(.31,.54,PAINT,'cdc4a6'),(.58,.42,PAINT,'c2b89a'),(.72,.44,GILT,'ffffff'),(.85,.35,PATINA,'ffffff')]:
                arch.box(p(c.x,h,c.z),p(r,0,0),UP*(.14 if h<.7 else .08),p(0,0,r*.8),mat,col)
            for dx in [-.21,.21]:
                arch.bar(p(c.x+dx,.81,z),p(c.x+dx,1.32,z),.092,PATINA)
        points=[ribpoint(i*math.pi/48,z) for i in range(49)]
        arch.tube(points,[.10+.055*abs(math.cos(i*math.pi/48)) for i in range(49)],PATINA,n=8)
        for side in [-1,1]:
            q=[ribpoint(i*math.pi/48,z,-.28,side*.095) for i in range(49)]
            arch.tube(q,[.038]*49,GILT,n=6)
        for i in range(0,48,2):
            a=i*math.pi/48;b=(i+2)*math.pi/48
            arch.bar(ribpoint(a,z,-.26,.09),ribpoint(b,z,-.008,.09),.022,PATINA,n=5)
        for i in range(1,20):
            a=math.pi*i/20
            arch.bar(ribpoint(a,z,-.29,-.12),ribpoint(a,z,.10,.12),.032,PATINA,n=5)
        for sign in [-1,1]:
            # Swept fan brackets sit just under the springing of the arches.
            for j in range(3):
                q=[p(sign*(6.48-.16*t-.21*t*t),1.12+(1.35+j*.34)*t,z+.24*math.sin(t*math.pi)) for t in np_lin(13)]
                arch.tube(q,[.036]*len(q),GILT,n=5)
        arch.finish()
    windows=Section('05  /  Fragmented smoky panes and longitudinal glazing bars')
    for side in [1,-1]:
        def arcangle(t):return t if side==1 else math.pi-t
        for j in range(5):
            t=arcangle(.13+j*.23)
            windows.bar(ribpoint(t,rows[0]),ribpoint(t,rows[-1]),.048 if j in [0,2] else .034,PATINA)
        for k in range(len(rows)-1):
            for j in range(5):
                if RNG.random()<( .49 if k<2 else .63):continue
                a=arcangle(.13+j*.23);b=arcangle(.13+(j+1)*.23);z=rows[k];zz=rows[k+1]
                q=[ribpoint(a,z,-.02),ribpoint(b,z,-.02),ribpoint(b,zz,-.02),ribpoint(a,zz,-.02)]
                mid=q[2].lerp(q[3],RNG.uniform(.16,.60)).lerp(q[1],.34)
                pts=[q[0],q[1],q[1].lerp(q[2],.80),mid,q[2].lerp(q[3],.78),q[3]] if j+k%2 else q
                smear=RNG.uniform(.03,.31)
                tex=[(smear,0),(1,0),(.95,.71),(.5,.56),(.24,.95),(.02,1)] if len(pts)==6 else [(smear,0),(1,0),(1,1),(0,1)]
                windows.face(pts,GLASS,uv=tex)
                windows.bar(pts[2],mid,.012,GILT)
    windows.finish()

def np_lin(n):return [i/(n-1) for i in range(n)]

def ribbon(sec,start,length,width,seed):
    rnd=random.Random(seed)
    points=[]
    for t in np_lin(22):
        mid=start+p(.36*math.sin(t*5+seed)*t,-t*length,.36*math.sin(1+t*6+seed)*t)
        theta=.4+math.sin(t*7+seed)*.55;w=width*(1-.36*t)
        points.append([mid+p(math.cos(theta)*w*s,.04*math.sin(t*7+s)*t,math.sin(theta)*w*s) for s in [-1,0,1]])
    for k,(a,b) in enumerate(zip(points,points[1:])):
        for j in [0,1]:sec.face([a[j],a[j+1],b[j+1],b[j]],DYE,'953e3c' if j==0 else 'b95543')
    for i in range(5):
        start=points[-1][0].lerp(points[-1][-1],i/4)
        sec.bar(start,start+p(.02,-rnd.uniform(.035,.16),.03),.011,DYE,'a54740',4)

def mobiles():
    sec=Section('06  /  Contact prints, gimbals and faded wind pennants')
    for j,(cx,cy,z,w,h) in enumerate([(-5.38,3.35,-.25,.60,1.16),(-4.35,4.38,-5.94,.60,1.23),(-5.10,2.62,-9.2,.47,.93),(5.25,3.49,-2.2,.56,1.08),(5.59,4.06,-8.47,.50,1.05),(3.52,5.49,-13.41,.53,1.06),(-1.92,6.14,-17.75,.42,.87)]):
        u=p(1,0,.14*math.sin(j+2));v=UP
        c=p(cx,cy,z);a=c-u*w-v*h;b=c+u*w-v*h;cc=c+u*w+v*h;d=c-u*w+v*h
        l=(j%4+.002)/4;r=(j%4+.998)/4
        sec.face([a,b,cc,d],PRINT,uv=[(l,.002),(r,.002),(r,.998),(l,.998)])
        for aa,bb in [(a,b),(b,cc),(cc,d),(d,a)]:sec.bar(aa,bb,.039,GILT)
        for e in [cc,d]:
            high=p(cx,cy+h+.49,z)
            sec.bar(e,high,.014,DARK)
        sec.bar(high,p(cx,8.33,z),.012,DARK)
        sec.tube([a-UP*.02,a-UP*.077],[.065,.027],GILT)
    for j,(t,z,length,w) in enumerate([(.47,.1,1.84,.135),(2.56,-3.6,1.97,.14),(2.31,-6.8,1.12,.10),(.60,-10.4,1.81,.105),(.38,-13.9,.85,.1),(2.63,-15.9,1.42,.14)]):
        ribbon(sec,ribpoint(t,z),length,w,j+19)
    sec.finish()

def salts():
    sec=Section('07  /  Halite shards and fallen pane splinters')
    for i in range(190):
        x=RNG.uniform(-13,13);z=RNG.uniform(-23,8)
        if -4.8<x<4.9 and z> -8:continue
        height=RNG.uniform(.025,.18);angle=RNG.random()*TAU
        c=p(x,height*.46-.01,z)
        dx=p(math.cos(angle),0,math.sin(angle))*height*.48
        dz=p(-math.sin(angle),0,math.cos(angle))*height*.34
        ring=[c+dx*math.cos(j*TAU/6)*RNG.uniform(.74,1.2)+dz*math.sin(j*TAU/6)*RNG.uniform(.85,1.15) for j in range(6)]
        top=[c+(v-c)*.73 + UP*(height*.43)+dx*.31 for v in ring]
        sec.face(top[::-1],PAINT,'d6ccaf')
        for j in range(6):
            k=(j+1)%6
            sec.face([ring[j]-UP*height*.52,top[j],top[k],ring[k]-UP*height*.52],PAINT,RNG.choice(['bcc0ae','cec5ab','b2b3a2','c1c1ac']))
        if i%12==0:
            for n in range(4):
                start=c+dx*n*.8+dz;sec.bar(start,start+UP*(height*.4+n*.027)+dx*.45,.018,GILT,n=4)
    # Bleached bladderworts grow on the floor beyond the clear exposure circle.
    for i in range(105):
        x=RNG.uniform(-8,8);z=RNG.uniform(-21,4)
        if abs(x)<4.8 and z>-7:continue
        pos=p(x,-.032,z);height=RNG.uniform(.14,.45)
        tip=pos+p(.10,height,.02);sec.bar(pos,tip,.009,PAINT,'8c805f',4)
        for j in range(4):
            a=pos.lerp(tip,.25+.16*j);b=a+p(((-1)**j)*height*.29,height*.18,.023)
            sec.bar(a,b,.006,PAINT,'a08f68',4)
            sec.tube([b,b+UP*.046,b+UP*.070],[.008,.021,.004],PAINT,'c3b28a',5)
    sec.finish()

horizon();salt_pan();architecture();mobiles();salts()
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'atrium.blend'),compress=True)
bpy.ops.object.select_all(action='SELECT')
bpy.context.view_layer.objects.active=bpy.context.selected_objects[0]
bpy.ops.object.join()
bpy.context.object.name='Sunprint Atrium'
bpy.ops.export_scene.gltf(filepath=str(OUT/'atrium.glb'),export_format='GLB',export_yup=True,export_animations=False,export_vertex_color='ACTIVE')
scratch.cleanup()
