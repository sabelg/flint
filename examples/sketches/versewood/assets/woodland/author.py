"""Author the complete Versewood environment and collectible studies in Blender.

Coordinates are in Flint metres (Y up). Each named object is editable in the
woodland.blend master and exports as a single GLB. Runtime effects move origins
at each word shrine. A seeded print process gives every page the same palette.
"""
from pathlib import Path
from math import sin, cos, pi, sqrt, exp, atan2
import random
import struct
import zlib
import bpy
import numpy as np
from mathutils import Vector

HERE = Path(__file__).resolve().parent
rng = random.Random(149217)
TAU = 2*pi
SITES = [(-4.4,2.2),(2.4,-5.8),(8.0,1.5)]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version=0
scene=bpy.context.scene
objects=[]
parts=[]
def vec(p): return Vector(p)
def xyz(p): return (p[0],-p[2],p[1])
def ground(x,z): return .32*sin(x*.22+z*.08)+.18*cos(z*.35)+.11*sin(x*.52-z*.23)
def pond(x,z): return ((x-6)/3.5)**2+((z-7)/2.1)**2
def rgb(h): return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))
def mix(a,b,t): return tuple(x+(y-x)*t for x,y in zip(a,b))
def col(a,b): return mix(rgb(a),rgb(b),rng.random())
def unit(a): return vec(a).normalized()
def at(x,z,offset=0): return vec((x,ground(x,z)+offset,z))
def ringvec(a): return vec((cos(a),0,sin(a)))
UP=vec((0,1,0))
paint=bpy.data.materials.new('Lichen, ink and plant pigment')
paint.use_nodes=True
att=paint.node_tree.nodes.new('ShaderNodeVertexColor');att.layer_name='Pigment'
shader=paint.node_tree.nodes.get('Principled BSDF')
shader.inputs['Roughness'].default_value=.9
paint.node_tree.links.new(att.outputs['Color'],shader.inputs['Base Color'])

class Sheet:
    """One painted mesh per print layer, with shared vertex indices at every joint."""
    def __init__(self,key,name,area='Scenery'):
        self.key=key;self.name=name;self.area=area
        self.v=[];self.f=[];self.c=[];self.uv=None;self.material=paint
    def vertex(self,p):
        self.v.append(xyz(p));return len(self.v)-1
    def face(self,inds,c):
        self.f.append(tuple(inds));self.c.append(c)
    def poly(self,vs,c):
        self.face([self.vertex(v) for v in vs],c)
    def leaf(self,b,e,w,n,c,alternate=None):
        b,e,w,n=map(vec,(b,e,w,n));d=e-b
        ids=[self.vertex(q) for q in [b,b+d*.32+w,b+d*.71+w*.68,e,b+d*.71-w*.68,b+d*.32-w,b+d*.44+n]]
        for k in range(6):self.face((ids[k],ids[(k+1)%6],ids[6]),c if k<3 or alternate is None else alternate)
    def tube(self,ps,rs,c,n=7):
        ps=[vec(p) for p in ps]; rings=[]
        for i,p in enumerate(ps):
            t=(ps[min(i+1,len(ps)-1)]-ps[max(0,i-1)]).normalized()
            ort=unit((.907,.092,.410)) if abs(t.x)<.8 else UP
            u=t.cross(ort).normalized();v=t.cross(u)
            rings.append([self.vertex(p+(u*cos(a*TAU/n)+v*sin(a*TAU/n))*rs[i]) for a in range(n)])
        for i,(a,b) in enumerate(zip(rings,rings[1:])):
            for j in range(n):
                k=(j+1)%n;self.face([a[j],a[k],b[k],b[j]],c(i,j) if callable(c) else c)
        self.face(reversed(rings[0]),c(0,0) if callable(c) else c)
        self.face(rings[-1],c(len(rings)-2,0) if callable(c) else c)
    def jewel(self,p,radii,c,n=9,levels=5,irregular=.10):
        p=vec(p);rx,ry,rz=radii;twist=rng.random()*TAU
        xs=[rng.uniform(1-irregular,1+irregular) for k in range(n)]
        rings=[]
        for j in range(levels+1):
            v=j*pi/levels-pi/2; rr=max(.002,cos(v))
            ids=[]
            for k in range(n):
                a=TAU*k/n+twist+.085*sin(v*1.6+k)
                ids.append(self.vertex(p+vec((rx*rr*cos(a)*xs[k],sin(v)*ry,rz*rr*sin(a)*xs[k]))))
            rings.append(ids)
        for j in range(levels):
            for k in range(n):
                q=(k+1)%n
                self.face([rings[j][k],rings[j+1][k],rings[j+1][q],rings[j][q]],c(j,k) if callable(c) else c)
    def assemble(self,offset=(0,0,0)):
        data=bpy.data.meshes.new(self.name);data.from_pydata(self.v,[],self.f);data.update()
        data.materials.append(self.material)
        if self.uv:
            uv=data.uv_layers.new(name='Painted paper')
            for loop in data.loops:uv.data[loop.index].uv=self.uv[loop.vertex_index]
        else:
            attr=data.color_attributes.new(name='Pigment',type='BYTE_COLOR',domain='CORNER')
            # Blender stores BYTE_COLOR in sRGB memory, exposed as linear floats here.
            for poly,c in zip(data.polygons,self.c):
                for idx in poly.loop_indices:attr.data[idx].color=(*c,1)
        ob=bpy.data.objects.new(self.name,data)
        group=bpy.data.collections.get(self.area)
        if not group:
            group=bpy.data.collections.new(self.area);scene.collection.children.link(group)
        group.objects.link(ob);ob.location=xyz(offset);objects.append((self.key,ob))
        return ob

def ground_print():
    # An original packed 1024-square color print. Mineral washes, a winding scuffed
    # path and directional chalk hatching are drawn at the scale of the fox's paws.
    n=1024
    X,Z=np.meshgrid(np.linspace(-36,36,n),np.linspace(-34,30,n))
    D=((X-6)/3.5)**2+((Z-7)/2.1)**2
    shade=np.clip(.45+.22*np.sin(.47*X+.29*Z)+.17*np.cos(.68*Z+np.sin(.36*X))+.12*np.sin(X*.24-Z*1.1),0,1)
    base=np.array([57.,105.,90.])+(np.array([151.,168.,101.])-np.array([57.,105.,90.]))*shade[:,:,None]
    ray=np.exp(-(np.sin(.20*X-.12*Z+.15*np.sin(Z))/.49)**2)*.39
    base+=ray[:,:,None]*np.array([59.,47.,9.])
    center=-2.05-2.1*np.sin(Z*.40)
    path=np.exp(-((X-center)/(1.05+.15*np.sin(Z)))**4)*.65
    path=np.maximum(path,.60*np.exp(-((Z-(-4+.62*X+.042*X*X))/1.10)**4)*np.exp(-((X-2)/8)**6))
    base=base*(1-path[:,:,None])+np.array([188,173,119])*path[:,:,None]
    coast=np.exp(-((D-1.17)/.30)**2)
    base=base*(1-.48*coast[:,:,None])+np.array([168,157,124])*.48*coast[:,:,None]
    # Restrained broken cross-hatching keeps the paper legible at low pixel ratios.
    h1=np.clip((np.sin(27*X-37*Z+.5*np.sin(9*X))+np.cos(11*X+20*Z)-1.12)*.99,0,1)
    base-=h1[:,:,None]*np.array([14.,13.,8.])
    noise=np.random.default_rng(191).normal(0,2.1,(n,n,1))
    pixels=np.asarray(np.clip(base+noise,0,255),dtype=np.uint8)
    raw=b''.join(b'\0'+row.tobytes() for row in pixels)
    def chunk(tag,data):return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data)&0xffffffff)
    png=b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',n,n,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw,9))+chunk(b'IEND',b'')
    path=HERE/'meadow-print.png';path.write_bytes(png)
    im=bpy.data.images.load(str(path));im.pack()
    mat=bpy.data.materials.new('Hand-printed meadow ground')
    mat.use_nodes=True
    bs=mat.node_tree.nodes.get('Principled BSDF')
    bs.inputs['Roughness'].default_value=.96
    tex=mat.node_tree.nodes.new('ShaderNodeTexImage');tex.image=im
    mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Base Color'])
    mat.node_tree.links.new(tex.outputs['Color'],bs.inputs['Emission Color'])
    bs.inputs['Emission Strength'].default_value=.24
    land=Sheet('ground','Grassy contour paper');land.material=mat;land.uv=[]
    side=101
    for j in range(side):
        z=-34+64*j/(side-1)
        for i in range(side):
            x=-36+72*i/(side-1);depth=max(0,1.38-pond(x,z))
            land.vertex((x,ground(x,z)-depth*.48,z));land.uv.append((i/(side-1),1-j/(side-1)))
    for j in range(side-1):
        for i in range(side-1):
            k=j*side+i;land.face([k,k+side,k+side+1,k+1],None)
    land.assemble()

def horizons():
    hills=Sheet('horizons','Folded ridges and distant woods')
    for band,(z,y,depth) in enumerate([(-63,15,9),(-49,10,6),(-37,7,4)]):
        a=rgb(['B6B8AC','90ABA5','668E89'][band]); b=rgb(['D2C7AC','AEC2AA','88AA97'][band])
        rings=[]
        for k in range(85):
            x=(k-42)*2.35
            h=y+1.4*sin(x*.14+band*2)+1.95*cos(x*.065+band)+.85*sin(x*.32)
            rings.append([hills.vertex((x,-5,z+depth)),hills.vertex((x,h*.36,z+depth*.53)),
                          hills.vertex((x,h*.75,z+.4*sin(k*.7))),hills.vertex((x,h,z-depth*.57))])
        for k in range(len(rings)-1):
            for j in range(3):
                u=rings[k];v=rings[k+1]
                hills.face([u[j],v[j],v[j+1],u[j+1]],mix(a,b,.15+.18*j+.16*sin(k*.46)))
    # Ink silhouettes of firs etched into the near ridge.
    for k in range(152):
        x=rng.uniform(-52,52); z=rng.uniform(-37,-28); y=ground(x,z); h=rng.uniform(2.8,7.8); w=h*rng.uniform(.12,.21)
        q=vec((x,y,z));sw=vec((w,0,.18*w))
        for j in range(4):
            c=col('697F7F','889F90');t=.15+j*.19
            hills.poly([q+UP*h*t-sw*(1-t),q+UP*h*(.58+.14*j),q+UP*h*t+sw*(1-t)],c)
    hills.assemble()

def birch(wood,foliage,x,z,h,near):
    base=at(x,z,-.30);r=h*rng.uniform(.022,.033)
    tx,tz=rng.uniform(-1.1,1.1),rng.uniform(-.65,.65)
    def axis(t):return base+vec((tx*t*t,h*t,tz*t*t))
    wood.tube([axis(t) for t in [0,.13,.39,.60,.82,1.0]],
              [r*1.50,r,r*.84,r*.65,r*.42,r*.14],
              lambda i,j: mix(rgb('B1B5A5') if i==0 else rgb('CCD1B9'),rgb('F1E9CA'),.16+.68*(j%6)/5),9)
    # Lenticular bark scars wrap around the surface in discontinuous arcs.
    for k in range(25 if near else 10):
        t=rng.uniform(.045,.88); center=axis(t);rad=r*(1-.73*t);a=rng.uniform(0,TAU)
        vs=[]
        for u in range(4):
            d=u/3;angle=a+d*1.45
            vs.append(center+ringvec(angle)*rad*1.15+UP*(.016*sin(u*1.42)))
        for u in range(3):
            wood.poly([vs[u],vs[u+1],vs[u+1]+UP*(.022+.031*sin((u+.5)*pi/3)),vs[u]+UP*.026],rgb('686D68'))
    if near:
        for k in range(3):
            t=.19+.145*k;rr=r*(1-.74*t);a=.40+k*.82
            c=axis(t)+ringvec(a)*rr*1.15
            side=ringvec(a+pi/2)*rr*.66
            wood.poly([c-side,c+UP*.080,c+side,c-UP*.046],rgb('717970'))
            wood.poly([c-side*.48,c+UP*.035,c+side*.58,c-UP*.009],rgb('D8CAB0'))
    for k in range(8 if near else 5):
        level=.34+k*(.57/(7 if near else 4));a=k*2.4+tx;dir=ringvec(a)
        p=axis(level);extent=h*(1.17-level)*rng.uniform(.27,.40)
        mid=p+dir*extent*.61+UP*.41
        end=p+dir*extent+UP*(h*.25)
        wood.tube([p,mid,end],[r*.49,r*.24,.031],col('A4AEA1','D6D3B8'),6)
        secondary=end-dir*.52+ringvec(a+.85)*.83+UP*.34
        wood.tube([mid,secondary],[r*.21,.022],rgb('B0B8A7'),5)
        for j in range(34 if near else 14):
            b=rng.uniform(0,TAU);rr=sqrt(rng.random())
            q=end+vec((rr*cos(b)*1.54,rng.uniform(-.45,.68),rr*sin(b)*1.16))
            d=ringvec(b)*rng.uniform(.36,.70)+UP*rng.uniform(-.21,.17)
            w=ringvec(b+pi/2)*rng.uniform(.13,.23)
            cf=col('7DA48A','D6C581') if j%6 else col('CBD294','F3D79C')
            foliage.leaf(q-d*.30,q+d,w,UP*.05,cf,mix(cf,rgb('808D6C'),.16))
    for k in range(4 if near else 0):
        a=k*TAU/4+.41;d=ringvec(a)
        wood.tube([base+UP*.68,base+UP*.20+d*r,base+UP*.21+d*.65],[r*.37,r*.48,.025],rgb('8F8F7D'),6)

def forests():
    bark=Sheet('birches','Curved paper birches and roots')
    leaves=Sheet('canopy','Ivory, sage and gold canopy')
    for x,z,h in [(-6.7,-.9,5.7),(-7.2,-1.2,6.6),(-8.8,-1.8,6.4),(-7.9,-2.1,4.6),(4.7,-9.9,7.2),(9.4,-4.0,6.3),(-11.8,4.1,5.3),(-12.4,4.0,5.9),(12.5,1.8,6.2)]:
        birch(bark,leaves,x,z,h,True)
    for k in range(68):
        x=rng.uniform(-32,32);z=rng.uniform(-28,14)
        if abs(x)<12.8 and z>-10.8:continue
        birch(bark,leaves,x,z,rng.uniform(4.25,8.2),False)
    bark.assemble();leaves.assemble()

def rocks(m,p,sz,moss=True):
    hue=col('7C9488','B9BEA0');n=9
    m.jewel(p,(sz*1.16,sz*.47,sz*.89),
            lambda i,j:mix(hue,rgb('BCC79C') if moss and i>=3 else rgb('879E93'),.22+.34*sin((i+j+1)*2.5)),n,4,.21)
    if sz>.37 and moss:
        for k in range(5):
            a=rng.random()*TAU
            q=vec(p)+ringvec(a)*sz*rng.uniform(.05,.48)+UP*sz*.43
            m.jewel(q,(sz*.13,sz*.05,sz*.09),col('879B77','B5BF83'),6,2)

def pool():
    water=Sheet('pool','Kingfisher pool, ripples and reflected reeds')
    sedge=Sheet('shore','Shingle margin, rushes and water lilies')
    center=vec((6,.173,7));rings=[]
    for k in range(19):
        t=.003+.997*k/18; ring=[]
        for j in range(80):
            a=j*TAU/80;rr=t*(1+.043*sin(5*a)+.028*cos(3*a))
            ring.append(water.vertex(center+vec((3.63*rr*cos(a),.003*sin(a*8+t*7),2.28*rr*sin(a)))))
        rings.append(ring)
    for k in range(18):
        for j in range(80):
            q=(j+1)%80;a=j*TAU/80
            t=k/17
            c=mix(rgb('397D83'),rgb('81B4A1'),.15+.69*t**3+.1*sin(3*a+.6*k))
            water.face([rings[k][j],rings[k][q],rings[k+1][q],rings[k+1][j]],c)
    for k in range(140):
        a=rng.uniform(0,TAU);r=sqrt(rng.random())*.93
        q=center+vec((3.5*r*cos(a),.019,2.2*r*sin(a)))
        l=rng.uniform(.04,.30)
        water.poly([q-vec((l,0,0)),q-vec((0,0,.017)),q+vec((l*1.4,0,.03)),q+vec((0,0,.014))],col('77ABAA','C9D9BB'))
    for j in range(40):
        a=rng.uniform(0,TAU);r=rng.uniform(.72,.95)
        p=center+vec((3.5*r*cos(a),.030,2.1*r*sin(a)))
        rad=rng.uniform(.09,.22)
        # A cleft circle with a pale midrib and folded edge.
        for k in range(12):
            t=(k/13)*TAU+a;v=((k+1)/13)*TAU+a
            sedge.poly([p+UP*.014,p+ringvec(t)*rad,p+ringvec(v)*rad],col('6F987D','ACC28B'))
        if j%6==0:
            for k in range(10):
                a=k*TAU/10;d=ringvec(a)
                sedge.leaf(p,p+d*.13+UP*(.05+.045*(k%2)),ringvec(a+pi/2)*.034,UP*.03,col('F2C6B4','FFF0CF'))
            sedge.jewel(p+UP*.04,(.035,.022,.035),rgb('E2A961'),6,2)
    for j in range(80):
        a=rng.uniform(0,TAU);r=rng.uniform(1.0,1.14)
        p=center+vec((3.58*r*cos(a),-.07,2.2*r*sin(a)))
        if j%3: rocks(sedge,p,rng.uniform(.055,.21),False)
        else:
            for i in range(4):
                d=ringvec(a+i*1.32);h=rng.uniform(.31,.81)
                sedge.leaf(p,p+d*.20+UP*h,ringvec(a+i+pi/2)*.03,d*.013,col('798D65','C1B57B'))
                if i%2==0:
                    tip=p+d*.08+UP*h
                    sedge.tube([p,tip,tip+UP*.16],[.012,.025,.018],lambda u,j:rgb('8D976C') if u==0 else rgb('8B674C'),5)
    water.assemble();sedge.assemble()

def understory():
    field=Sheet('understory','Tussocks, silver seed heads and maidenhair fern')
    stones=Sheet('erratics','Lichen stones and fallen wood')
    for k in range(4800):
        x=rng.uniform(-21,22);z=rng.uniform(-20,16)
        if pond(x,z)<1.31:continue
        p=at(x,z,.021);a=rng.random()*TAU
        # Footprints of sunlight are left open along the path.
        if abs(x-(-2.05-2.1*sin(z*.40)))<.85 and k%4:continue
        hue=col('648F77','A8B684')
        h=rng.uniform(.09,.29)
        for j in range(3):
            b=a+j*1.7;d=ringvec(b);q=p+d*.073
            field.poly([q-d*.017,q+ringvec(b+pi/2)*.025,q+d*(h*.48)+UP*h],hue)
        if k%37==0:
            tip=p+UP*.43+ringvec(a)*.08
            field.tube([p,tip],[.010,.007],rgb('83976D'),4)
            for j in range(4):
                b=a+j*1.5;field.leaf(tip-UP*j*.026,tip+ringvec(b)*.063+UP*(.08-j*.026),ringvec(b+pi/2)*.016,UP*.009,col('D1C699','E4D2A1'))
    for k in range(88):
        x=rng.uniform(-14,14);z=rng.uniform(-11,12)
        if pond(x,z)<1.34:continue
        p=at(x,z,.024);shape=rng.uniform(.29,.58)
        for j in range(5):
            a=j*TAU/5+.04*k;d=ringvec(a);across=ringvec(a+pi/2)
            end=p+d*shape+UP*shape*.50
            for i in range(1,7):
                t=i/7; q=p+d*shape*t+UP*shape*sin(t*2.4)*.59
                span=shape*.34*sin(t*pi)
                for sign in (-1,1):
                    tip=q+across*span*sign+d*span*.6+UP*.026
                    field.poly([q,tip,q+d*.055],col('5F8770','94AA7A'))
    for k in range(88):
        x=rng.uniform(-15,16);z=rng.uniform(-14,12)
        if pond(x,z)>1.30 and abs(x+2+2*sin(z*.4))>1.3:
            rocks(stones,at(x,z,-.07),rng.uniform(.12,.48),True)
    # Birch windfall and a tiered shelf-fungus colony beyond the clearing.
    q=at(-8.6,-6.4,.24);d=unit((1,.08,-.35))
    stones.tube([q+d*i for i in (0,.31,2.7,3.1)],[.27,.31,.24,.19],lambda i,j:col('8C9380','B6B29A'),11)
    for i in range(17):
        t=rng.uniform(.2,2.7)
        stones.jewel(q+d*t+vec((0,.23,.18)),(.13,.045,.13),col('BD9B76','D5BD8F'),7,3)
    # Larger bracken fans, curled tips, beech litter and pearl campion grow in
    # composed groups. Their size remains legible from a phone-sized camera.
    for k in range(65):
        x=rng.uniform(-13,13);z=rng.uniform(-12,10)
        if pond(x,z)<1.4 or abs(x+2.05+2.1*sin(z*.40))<1.3:continue
        p=at(x,z,.03)
        for j in range(5):
            a=.31*k+j*TAU/5;d=ringvec(a);v=ringvec(a+pi/2)
            scale=rng.uniform(.35,.68)
            start=p+v*.03
            for n in range(3,10):
                t=n/10;root=start+d*scale*t+UP*scale*.84*sin(2.7*t)
                for sign in (-1,1):
                    tip=root+d*scale*.17+v*sign*scale*.31*sin(pi*t)
                    field.leaf(root,tip,d*scale*.048,UP*.018,col('547E69','8BB387'),rgb('6D9577'))
        if k%2==0:
            for j in range(9):
                q=p+ringvec(j*2.399)*rng.uniform(.21,.73)
                q.y=ground(q.x,q.z)+.018
                d=ringvec(rng.random()*TAU)
                field.leaf(q-d*.09,q+d*.09,vec((-d.z,.08,d.x))*.045,UP*.009,col('AC986C','CCA874'))
    drifts=[(-3.0,5.1),(1.55,3.25),(8.65,-1.50),(-6.25,.1),(4.7,-6.9),(-9.1,5.7),(.3,-1.3),(4.1,8.4)]
    for x,z in drifts:
        for j in range(27):
            a=rng.uniform(0,TAU);r=sqrt(rng.random())
            xx=x+1.12*r*cos(a);zz=z+.61*r*sin(a)
            if pond(xx,zz)<1.17:continue
            q=at(xx,zz);h=rng.uniform(.16,.41);top=q+UP*h
            field.tube([q,top],[.008,.005],rgb('71967A'),4)
            for k in range(5):
                b=a+k*TAU/5;d=ringvec(b)
                field.leaf(top,top+d*.061+UP*.035,ringvec(b+pi/2)*.026,UP*.012,col('F3E4BD','FFF3D5'))
            field.jewel(top+UP*.022,(.018,.016,.018),rgb('DAB36B'),5,2)
    field.assemble();stones.assemble()

def word_shrines(i):
    loc=SITES[i];offset=at(*loc);area=['Ember garden','Hush garden','Drift garden'][i]
    stone=Sheet('cairn-'+str(i),area+' monument',area)
    token=Sheet('seed-'+str(i),area+' talisman',area)
    flowers=Sheet('flowers-'+str(i),area+' flowers',area)
    moths=Sheet('moths-'+str(i),area+' moths',area)
    halo=Sheet('halo-'+str(i),area+' pollen halo',area)
    accent=[rgb('F08F70'),rgb('E5BF65'),rgb('BAABE4')][i]
    # Each cairn is a hand-cut standing stone on a partly buried tor of slate.
    rocks(stone,(0,.11,0),.73)
    for k in range(5):
        a=TAU*k/5+.42*i; d=ringvec(a)
        rocks(stone,d*.47+UP*.07,.24+rng.random()*.15)
    w=[.32,.27,.37][i];h=[.76,.88,.71][i];depth=.19
    silhouette=[(-w,.24),(-w*.92,h),(-w*.46,h+.20),(w*.28,h+.25),(w*.87,h+.11),(w,h*.47),(w*.83,.22)]
    front=[stone.vertex((x,y,depth*(1-.08*k))) for k,(x,y) in enumerate(silhouette)]
    back=[stone.vertex((x*.82,y-.02,-depth)) for x,y in silhouette]
    hub=stone.vertex((-.06,h*.70,depth*1.18))
    for k in range(len(front)):
        j=(k+1)%len(front)
        stone.face([front[k],front[j],hub],col('9EA79A','C2C3AA'))
        stone.face([front[j],front[k],back[k],back[j]],col('899B91','ABAD93'))
    stone.face(back,rgb('91A093'))
    # Moss-filled incised emblems and aged brass border face the returning fox.
    wordmark=[[(0,.70),(-.12,.56),(-.09,.46),(.02,.43),(.11,.51),(.06,.59),(0,.70)],
              [(-.12,.47),(0,.59),(.10,.67),(0,.61),(0,.73),(-.02,.59),(-.12,.67)],
              [(-.14,.47),(.12,.69),(.15,.73),(.06,.56),(-.03,.49),(-.14,.47)]][i]
    stroke=[vec((x,y+.06,.237)) for x,y in wordmark]
    stone.tube(stroke,[.012]*len(stroke),rgb('677662'),5)
    for k in range(2):
        a=.30+k*.19
        stone.tube([(-.16,.31+a*.13,.22),(-.04,.34+a*.13,.24),(.14,.31+a*.13,.22)],[.013,.014,.009],col('AB956D','CBB58B'),5)
    stone.assemble(offset)
    # Seed relics carry large, contrasting silhouettes at gameplay distance.
    if i==0:
        token.jewel((0,.26,0),(.14,.27,.14),col('B36F53','E09761'),9,5)
        for layer in range(3):
            for k in range(7):
                a=k*TAU/7+.41*layer;d=ringvec(a)
                p=d*(.10-.016*layer)+UP*(.06+.12*layer)
                token.leaf(p,p+d*(.14-.035*layer)+UP*(.27+.033*layer),ringvec(a+pi/2)*.092,d*.038,
                           accent if k%2 else rgb('F9AA77'),rgb('D77B62'))
    elif i==1:
        for k in range(3):
            a=k*TAU/3+.2;d=ringvec(a)
            token.jewel(d*.065+UP*.12,(.073,.113,.073),rgb('B98D56'),7,4)
            token.leaf(d*.051+UP*.13,d*.36+UP*.50,ringvec(a+pi/2)*.11,UP*.044,rgb('F4D387'),rgb('D5AC66'))
            token.tube([d*.06+UP*.17,d*.20+UP*.34,d*.35+UP*.49],[.012,.009,.003],rgb('BCA36B'),5)
    else:
        token.jewel((0,.22,0),(.073,.21,.068),rgb('B29ACA'),8,4)
        for sign in (-1,1):
            token.leaf((0,.23,0),(sign*.37,.56,-.01),(0,.11,.075),(0,.015,.07),rgb('CDBCF0'),rgb('A096C6'))
            token.leaf((0,.22,.01),(sign*.23,.17,-.13),(0,.065,.069),(0,.01,.04),rgb('E4D0D9'),accent)
    token.assemble(offset+UP*.91)
    for k in range(61):
        a=rng.uniform(0,TAU);r=.75+sqrt(rng.random())*3.12;u,v=r*cos(a),r*sin(a)
        q=vec((u,ground(loc[0]+u,loc[1]+v)-offset.y+.025,v))
        h=rng.uniform(.26,.61);d=ringvec(a)
        bloom=q+UP*h+d*.07
        flowers.tube([q,q+UP*h*.55-d*.04,bloom],[.011,.009,.006],rgb('658C75'),5)
        for n in range(3):
            b=a+n*2.33;dir=ringvec(b);start=q+UP*h*(n*.15+.13)
            flowers.leaf(start,start+dir*.14+UP*h*.27,ringvec(b+pi/2)*.036,UP*.020,col('648F76','95AC78'))
        if i==0:
            for n in range(5):
                b=a+n*TAU/5;dir=ringvec(b);side=ringvec(b+pi/2);l=rng.uniform(.115,.163)
                rim=bloom+dir*l+UP*.11
                flowers.poly([bloom,bloom+dir*l*.68+side*l*.8+UP*.065,rim+side*l*.52,rim,rim-side*l*.54,bloom+dir*l*.66-side*l*.70+UP*.05],
                             col('D86A57','FAAF83'))
            flowers.jewel(bloom+UP*.060,(.042,.028,.042),rgb('795948'),7,3)
        elif i==1:
            for n in range(7):
                b=a+n*2.39;dir=ringvec(b)
                head=bloom+dir*(.06+.06*(n%2))+UP*(.025*(n%3))
                flowers.tube([bloom-UP*.072,head],[.006,.005],rgb('8C9B6F'),4)
                flowers.jewel(head,(.042,.031,.037),col('E4B95E','FFE5A0'),6,3)
        else:
            for n in range(6):
                b=a+n*TAU/6;dir=ringvec(b)
                tall=.125 if n%2 else .042
                flowers.leaf(bloom,bloom+dir*(.085 if n%2 else .145)+UP*tall,ringvec(b+pi/2)*.062,UP*.035,
                             col('AF9DCA','DDD0E7'),accent)
            flowers.jewel(bloom+UP*.04,(.026,.03,.026),rgb('F1D797'),6,2)
    flowers.assemble(offset)
    for k in range(9):
        a=k*2.39;d=ringvec(a);across=ringvec(a+pi/2)
        p=d*(.74+.15*k)+UP*(.62+.13*(k%4));size=.80+.13*(k%4)
        moths.tube([p-d*.073,p+d*.076],[.017,.024],rgb('725D55'),5)
        for sign in (-1,1):
            def wing(x,y,z):return p+across*(sign*x*size)+UP*y*size+d*z*size
            fore=[wing(0,0,.06),wing(.125,.115,.175),wing(.256,.195,.16),wing(.204,.135,.01),wing(.051,.05,-.016)]
            hind=[wing(0,0,0),wing(.19,.11,.03),wing(.168,.086,-.11),wing(.083,.048,-.17),wing(.02,.01,-.06)]
            moths.poly(fore,accent);moths.poly(hind,mix(accent,rgb('FACE9F'),.36))
            moths.poly([wing(.20,.159,.14),wing(.254,.198,.16),wing(.203,.140,.02)],rgb('746C77'))
            moths.poly([wing(.12,.109,.087),wing(.142,.118,.117),wing(.162,.128,.079),wing(.145,.12,.058)],rgb('FFF0B6'))
            moths.tube([wing(.009,.015,.054),wing(.061,.064,.120)],[.005,.003],rgb('8E746C'),4)
    moths.assemble(offset+UP*.24)
    # A brief ring of pollen released when the hovering token opens.
    for k in range(22):
        a=k*TAU/22;d=ringvec(a);p=d*(.81+.055*sin(a*3))+UP*(.14+.12*sin(a*5))
        halo.leaf(p,p+ringvec(a+.5)*.12+UP*.17,ringvec(a+pi/2)*.030,d*.010,
                  rgb('FFE7A7') if k%3 else accent)
    halo.assemble(offset+UP*.10)

def brush_shadow():
    s=Sheet('shadow','Fox contact, graphite wash','Fox contact')
    vs=36
    for j in range(5):
        r=(j+.004)/4
        for k in range(vs):
            t=TAU*k/vs
            s.vertex((.42*r*cos(t),.002*(1-r),.92*r*sin(t)))
    for j in range(4):
        c=mix(rgb('697A67'),rgb('8E9E7C'),j/4)
        for k in range(vs):
            a=j*vs+k;b=j*vs+(k+1)%vs;s.face([a,b,b+vs,a+vs],c)
    s.assemble((0,ground(0,7.2)+.05,7.2))

def save():
    for area in bpy.context.screen.areas:
        if area.type=='VIEW_3D':
            view=area.spaces.active;view.shading.color_type='VERTEX';view.overlay.show_overlays=False
            view.region_3d.view_location=(0,0,1)
            view.region_3d.view_distance=30
    bpy.ops.wm.save_as_mainfile(filepath=str(HERE/'woodland.blend'),compress=True)
    for key,ob in objects:
        bpy.ops.object.select_all(action='DESELECT');ob.select_set(True);bpy.context.view_layer.objects.active=ob
        anchor=ob.location.copy();ob.location=(0,0,0)
        bpy.ops.export_scene.gltf(filepath=str(HERE/(key+'.glb')),export_format='GLB',use_selection=True,
                                  export_vertex_color='MATERIAL',export_animations=False,export_yup=True)
        ob.location=anchor

ground_print();horizons();forests();pool();understory()
for i in range(3):word_shrines(i)
brush_shadow()
save()
