"""Build Ione Vale and Vellum. Run with blender -b -P author.py.
Modeling coordinates are x right, y up, z towards the audience.
The two independent wing GLBs use the shoulder specified in WINGS as origin.
"""
from math import cos, sin, pi, sqrt
from pathlib import Path
import random
import bpy
from mathutils import Vector

OUT = Path(__file__).resolve().parent
TAU = 2*pi
WINGS = {"left-wing": (.08,3.31,.37), "right-wing": (.08,3.31,-.37)}
rng = random.Random(321)
bpy.ops.wm.read_factory_settings(use_empty=True)
V = Vector
UP = V((0,1,0))
def rgb(s):
    v=[int(s[i:i+2],16)/255 for i in (0,2,4)]
    return (*[(a/12.92 if a<=.04045 else ((a+.055)/1.055)**2.4) for a in v],1)

colors = {
    'ink':'182037','night':'172B4A','blue':'315276','blue2':'42627C','denim':'566F83','lining':'99632E',
    'sun':'F1B443','sunlit':'FFE3A3','amber':'D38936','russet':'A55739','red':'B53D41','cherry':'782736',
    'skin':'AE7053','blush':'B97559','lip':'8A4A46','skinlight':'D79269','hair':'302D37','curl':'4D3E45',
    'ivory':'E4D6B7','porcelain':'F6EAD0','shadowbone':'AB9B88','eye':'251F32','iris':'718A7E',
    'brass':'C8995D','edge':'F1CC89','black':'181A29','leather':'4C3538','shoe':'453438','glass':'426775',
    'opal':'A5E4D2','slate':'35485B','midnight':'20263D','indigo':'343754','violet':'4B4962','smoke':'67627B',
    'silver':'A9B7C2','silverdark':'81909A','umber':'70534D','water':'5D8995','wax':'D25D4C',
}
rgba={k:rgb(v) for k,v in colors.items()}
def shader(name,metal,rough):
    m=bpy.data.materials.new(name); m.use_nodes=True
    bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
    attr=m.node_tree.nodes.new('ShaderNodeVertexColor');attr.layer_name='Pigment'
    m.node_tree.links.new(attr.outputs['Color'],bs.inputs['Base Color'])
    return m
MAT = [shader('Mineral dyes on cloth and paper',.03,.76),shader('Polished camera metal and gilding',.48,.32)]
collections={}
for name in ('hero','creature','left-wing','right-wing'):
    col=bpy.data.collections.new(name);bpy.context.scene.collection.children.link(col);collections[name]=col
group='hero'
def pos(p):
    x,y,z=p
    if group=='hero':
        # A three-quarter profile lets the audience see the cheek, the lens and coat frontage.
        a=.27;x,z=cos(a)*x-sin(a)*z,sin(a)*x+cos(a)*z
    return (x,-z,y)
def obj(name,vs,faces,pigment,smooth=False,metal=False):
    mesh=bpy.data.meshes.new(name);mesh.from_pydata([pos(p) for p in vs],[],faces);mesh.update()
    mesh.materials.append(MAT[int(metal)])
    attr=mesh.color_attributes.new(name='Pigment',type='BYTE_COLOR',domain='CORNER')
    if isinstance(pigment,str):pigment=[pigment]*len(faces)
    for poly,colour in zip(mesh.polygons,pigment):
        poly.use_smooth=smooth
        for loop in poly.loop_indices:attr.data[loop].color=rgba[colour]
    ob=bpy.data.objects.new(name,mesh);collections[group].objects.link(ob);return ob
def loft(name,rows,color,seg=32,pleat=0,smooth=True,metal=False):
    """Horizontal silhouette sections x,y,z, fore/aft radius, depth radius."""
    vs=[];fs=[];cs=[]
    for i,(x,y,z,rx,rz) in enumerate(rows):
        for j in range(seg):
            a=j*TAU/seg;f=1+pleat*(1-i/(len(rows)-1))*(.6*cos(7*a+.3)+.4*cos(11*a))
            vs.append((x+rx*cos(a)*f,y,z-rz*sin(a)*f))
    for i in range(len(rows)-1):
        for j in range(seg):
            k=i*seg+j;l=i*seg+(j+1)%seg;fs.append((k,l,l+seg,k+seg));cs.append(color(i,j) if callable(color) else color)
    fs.extend((tuple(reversed(range(seg))),tuple(range((len(rows)-1)*seg,len(rows)*seg))))
    cs.extend((cs[0],cs[-1]));return obj(name,vs,fs,cs,smooth,metal)
def egg(name,c,r,col,metal=False):
    x,y,z=c;a,b,d=r
    return loft(name,[(x,y+b*sin(t),z,max(.001,a*cos(t)),max(.001,d*cos(t))) for t in [-pi/2+i*pi/14 for i in range(15)]],col,24,metal=metal)
def tube(name,points,radii,col,n=12,metal=False):
    pts=[V(p) for p in points];vs=[];fs=[]
    for i,p in enumerate(pts):
        axis=(pts[min(len(pts)-1,i+1)]-pts[max(0,i-1)]).normalized()
        u=axis.cross(V((0,0,1)) if abs(axis.z)<.88 else V((1,0,0))).normalized();v=axis.cross(u).normalized()
        r=radii[i] if isinstance(radii,(list,tuple)) else radii
        for j in range(n):vs.append(p+r*(u*cos(j*TAU/n)+v*sin(j*TAU/n)))
    for i in range(len(pts)-1):
        for j in range(n):
            k=i*n+j;l=i*n+(j+1)%n;fs.append((k,l,l+n,k+n))
    fs.extend((tuple(reversed(range(n))),tuple(range((len(pts)-1)*n,len(pts)*n))))
    return obj(name,vs,fs,col,True,metal)
def wire(name,pts,r,col,metal=False):return tube(name,pts,r,col,8,metal)
def patch(name,pts,col,metal=False):
    return obj(name,pts,[tuple(range(len(pts)))],col,False,metal)
def box(name,p,d,col,metal=False):
    x,y,z=p;a,b,c=[k/2 for k in d]
    vs=[(x+i*a,y+j*b,z+k*c) for i,j,k in [(-1,-1,-1),(1,-1,-1),(1,1,-1),(-1,1,-1),(-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1)]]
    return obj(name,vs,[(3,2,1,0),(4,5,6,7),(0,1,5,4),(3,7,6,2),(0,4,7,3),(1,2,6,5)],col,False,metal)
def wheel(name,x,y,z,r,width,col,metal=True):
    return tube(name,[(x-width/2,y,z),(x+width/2,y,z)],r,col,32,metal)
def stitch(name,coords,col='edge',r=.006):
    return wire(name,coords,r,col)
def build_module(name):
    source = OUT / (name + '.py')
    exec(compile(source.read_text(), str(source), 'exec'), globals())

build_module('tailoring')
tube('Neck',[(0,1.47,0),(.015,1.71,0)],[.085,.083],'skin',24)
body_parts = set(collections['hero'].objects)
build_module('portrait')
head_parts = set(collections['hero'].objects) - body_parts
build_module('instrument')
instrument_parts = set(collections['hero'].objects) - head_parts - body_parts
build_module('complexion_palette')
bake_skin_palette(collections['hero'])
build_module('observe')
photographer = build_observation_rig(collections['hero'], head_parts, instrument_parts)

group='creature'
def feather(name,start,end,width,normal,bend,face='indigo',shadow='midnight',edge='brass',incision=True):
    """A curled leaf of folded paper, with a raised keel and a narrow gilt deckle."""
    start,end,normal,bend=map(V,(start,end,normal,bend))
    direction=(end-start).normalized()
    across=direction.cross(normal).normalized()
    vs=[];fs=[];cs=[]
    n=11
    for j in range(n+1):
        t=j/n;mid=start.lerp(end,t)+bend*sin(pi*t)
        w=width*(.12*(1-t)+max(0,sin(pi*t**.95))**.69*(.75+.30*t)+.008)
        tilt=normal*.25*w*sin(pi*t)
        vs.extend([mid-across*w+tilt,mid-across*w*.89+tilt,mid+normal*w*.36,mid+across*w*.88-tilt,mid+across*w-tilt])
    for j in range(n):
        for i,c in enumerate((edge,shadow,face,edge)):
            a=j*5+i;fs.append((a,a+1,a+6,a+5));cs.append(c)
    obj(name,vs,fs,cs)
    if incision:
        # Short scored grooves retreat into the outer edge as a page curls.
        for j in [4,6,8]:
            p=V(vs[j*5+2]);q=V(vs[(j+1)*5+4]);s=V(vs[(j+1)*5+2])
            patch('Embossed foil scribe',[p.lerp(q,.18)+normal*.007,p.lerp(q,.92)+normal*.007,s.lerp(q,.27)+normal*.007],'silverdark')

# Long legs bend at the hock then straighten into three pale articulated toes.
for s in [-1,1]:
    shift=.29 if s<0 else -.135;z=.229*s
    thigh=(shift-.03,2.62,z*.78);hock=(shift+.22,1.40,z*1.1);ankle=(shift-.045,.185,z*1.38)
    tube('Oiled steel thigh', [thigh,(shift+.065,2.11,z),hock],[.121,.075,.06],'midnight',12)
    egg('Folded tarsal knuckle',hock,(.107,.095,.079),'brass',True)
    tube('Long ink-lacquer shin',[hock,(shift+.144,.985,z*1.24),ankle],[.066,.044,.065],'indigo',12)
    for j in range(8):
        a=V(hock).lerp(V(ankle),.23+j*.084);b=a+V((0,.036,0))
        tube('Caliper leg band',[a,b],[.050,.051],'brass' if j%3==0 else 'slate',10)
    for j in range(4):
        point=V(ankle)+V((-.37-(.24 if j==1 else 0) if j!=3 else .31,-.133,(j-1)*.21*s if j!=3 else -.11*s))
        bend=V(ankle).lerp(point,.6)+V((0,-.061,0))
        tube('Articulated gold talon',[ankle,bend,point,point+V((-.05 if j!=3 else .056,-.045,.018*s))],[.041,.031,.022,.004],'brass',10,True)
# Paper torso: stiff pointed keel, curved laminated back and folios overlapping at the hip.
loft('Vellum • tapered breast and shoulder block',[(.05,2.37,0,.29,.19),(-.02,2.54,0,.58,.28),(.02,2.86,0,.91,.40),(.11,3.12,0,.98,.46),(.10,3.32,0,.81,.43),(-.10,3.51,0,.56,.29),(-.27,3.61,0,.28,.19)],lambda i,j:'indigo' if (j//3+i)%4==0 else 'midnight',32)
for s in [-1,1]:
    for row in range(3):
        for i in range(8):
            start=(-.76+i*.168,3.37-row*.17+.13*sin(i*.43),s*(.30+.05*sin(pi*i/8)-row*.032))
            end=(start[0]+.51+row*.035,start[1]-.48-row*.036,s*(.44-row*.06))
            feather('Flank covert',start,end,.11,(0,.32,s),(.08,.06,s*.12),['violet','slate','indigo'][(i+row)%3],'midnight','silverdark' if i%3 else 'brass',i%3==0)
    for j in range(7):
        start=(.36+.066*j,3.24+.016*j,.14*s)
        end=(1.70+.105*j,2.58+.060*j,(.35+j*.069)*s)
        feather('Lacquered tail ribbon',start,end,.119,(0,.8,.5*s),(.03,.21,.08*s),'indigo','violet','brass' if j%2 else 'red')
# S-shaped throat, with a ribbon edge of exposed ivory paper.
neck=[(-.54,3.22,.01),(-.83,3.49,.04),(-1.04,3.80,.07),(-1.13,4.11,.10),(-1.03,4.42,.13),(-.80,4.65,.16),(-.59,4.90,.19),(-.62,5.08,.19),(-.83,5.23,.19)]
nr=[.33,.30,.235,.196,.170,.157,.155,.166,.19]
tube('Serpentine binding of the neck',neck,nr,'slate',22)
for s in [-1,1]:
    for i in range(1,len(neck)-1):
        x,y,z=neck[i];r=nr[i]
        feather('Neck leaf', (x-.01,y+.11,z+s*r*.76),(x+.19,y-.35,z+s*r*.79),r*.74,(-.4,.1,s),(-.045,.037,s*.075),'porcelain' if i>=6 else 'smoke','shadowbone' if i>=6 else 'indigo','brass',False)
wire('Gilt spinal crease',[(x+r*.72,y,z) for (x,y,z),r in zip(neck,nr)],.022,'edge',True)
for i in range(6):
    x,y,z=neck[3];s=(i-2.5)*.078
    feather('Copper feather gorget',(x-.08,y-.02,z+s),(x-.34-i*.024,y-.63+abs(s)*.58,z+s*1.37),.088,(-.7,.05,1),(-.10,.06,.015),'wax' if i%2 else 'russet','cherry','brass',False)
# Ivory head: a periocular dark lacquer field below an angular mask and a long layered beak.
egg('Bone-white skull',(-.95,5.23,.19),(.348,.252,.205),'ivory')
for side in [-1,1]:
    s=side;z=.19+s*.181
    outline=[(-1.279,5.254,z),(-1.102,5.410,z+s*.009),(-.873,5.461,z-s*.036),(-.745,5.331,z+s*.013),(-.907,5.205,z+s*.029),(-1.106,5.163,z),(-1.188,5.194,z)]
    patch('Chiselled mask plane',outline,'porcelain')
    eye=[(-1.219,5.234,z+s*.024),(-1.11,5.321,z+s*.024),(-.967,5.335,z+s*.029),(-.890,5.316,z+s*.03),(-1.036,5.225,z+s*.03),(-1.137,5.211,z+s*.027)]
    patch('Lacquer eye socket',eye,'black')
    x=-1.085
    egg('Gilt iris bezel',(x,5.270,z+s*.034),(.047,.046,.022),'brass',True)
    egg('Jade eye lens',(x-.007,5.272,z+s*.047),(.032,.034,.014),'opal',True)
    egg('Vellum pupil',(x-.017,5.272,z+s*.057),(.011,.026,.005),'ink')
    stitch('Kintsugi seam along cheek',[(-.78,5.31,z+s*.023),(-.883,5.25,z+s*.024),(-.902,5.23,z+s*.026),(-1.042,5.17,z+s*.028)],'brass',.009)
    for i in range(3):
        feather('Crown folio',(-.91+i*.039,5.39,.19+.065*s),(-.47+i*.205,5.63-i*.078,.19+(i*.07+.10)*s),.066,(0,.62,s),(.09,.071,s*.026),'ivory','shadowbone','brass',False)
def blade(name,sections,colours):
    vs=[];fs=[];cs=[]
    for x,y,z,w,h in sections:vs.extend([(x,y+h,z),(x,y+.025,z+w),(x,y-h*.38,z),(x,y+.025,z-w)])
    for i in range(len(sections)-1):
        for j in range(4):
            a=i*4+j;b=i*4+(j+1)%4;fs.append((a,b,b+4,a+4));cs.append(colours[j])
    fs.extend([(0,3,2,1),tuple(range(len(vs)-4,len(vs)))]);cs.extend([colours[0]]*2);obj(name,vs,fs,cs)
blade('Ivory upper mandible',[(-1.17,5.215,.19,.139,.123),(-1.41,5.184,.21,.115,.100),(-1.70,5.132,.24,.061,.055),(-2.08,5.091,.27,.003,.005)],['porcelain','brass','brass','ivory'])
blade('Lower black paper bill',[(-1.18,5.155,.19,.117,.048),(-1.50,5.111,.22,.083,.043),(-2.059,5.081,.27,.003,.004)],['smoke','ink','ink','silverdark'])
for i in range(6):
    # Raised film-perforation glyphs are repeated in the crown and near primaries.
    t=i/6;x=-1.28-.38*t;z=.19+.127*(1-t*.6)
    egg('Beak engraving',(x,5.206-.048*t,z),(.015,.006,.006),'brass',True)
# Shoulder crests bridge the animal and rotating wings.
for s in [-1,1]:
    wingpivot=V((.08,3.31,.37*s))
    egg('Gilded scapula',wingpivot,(.26,.20,.12),'brass',True)
    for j in range(6):
        feather('Scapular ruff',(-.31+j*.07,3.48,.28*s),(.29+j*.14,3.06,.47*s),.122,(0,.3,s),(.04,.09,s*.08),'smoke','indigo','edge',False)
# Wing origins sit at the two brass scapulae. The nearer wing forms the high
# diagonal while the far wing has a more open fan towards the animal's head.
for group,s in [('left-wing',1),('right-wing',-1)]:
    elbow=V((.76 if s>0 else -.19,.85,.39*s));wrist=V((1.12 if s>0 else -.74,1.23,.79*s))
    tube('Patagium • flexible wing spar',[(0,0,0),elbow*.53,elbow,wrist],[.128,.113,.096,.067],'brass',16,True)
    # Broad origami sail with fold ridges divides into individually edged pinions.
    anchor=V((.12,-.13,.025*s))
    for i in range(11):
        t=i/10
        start=V((0,0,0)).lerp(elbow,t)
        end=V((.55 if s>0 else .20,-.69,.52*s)).lerp(V((1.69 if s>0 else -.92,.65,1.06*s)),t)
        feather('Secondary remex %02d'%(i+1),start,end,.197 if s>0 else .164,(.23,.34,s),(.105,.116,s*.072),'slate' if i%2 else 'indigo','midnight','brass' if i%3 else 'red')
    for i in range(12):
        t=i/11
        start=elbow.lerp(wrist,t)
        if s>0:
            end=V((2.19+.60*sin(pi*t)-.44*t,.51+1.69*t,.95+1.04*t))
        else:
            end=V((-.84-.80*sin(pi*t)-.94*t,.87+1.37*t,-1.17-.73*t))
        feather('Primary remex %02d'%(i+1),start,end,.236-.06*t,(.16,.28,s),(.21 if s>0 else -.12,.19,s*.11),
                ['violet','slate','indigo','smoke'][i%4],['midnight','indigo'][i%2], 'wax' if i%3==0 else 'edge')
    for i in range(14):
        t=i/13;start=V((0,0,0)).lerp(wrist,t)
        end=start+V((.46 if s>0 else -.32,-.16+.10*t,s*(.22+.14*t)))
        feather('Marginal covert with stippled tip',start+V((0,.05,s*.035)),end,.114,(.2,.44,s),(.045,.088,s*.075),'silverdark' if i%3==0 else 'smoke','indigo','edge',False)
# The .blend keeps sculpt layers editable and displays the full paired cast.
# glTF batches dye-compatible geometry and bakes transforms to a single origin.
bpy.context.preferences.filepaths.save_version=0
def translation(group):
    if group=='hero':return V((-3.5,0,0))
    base=V((1.05,0,0))
    if group in WINGS:
        x,y,z=WINGS[group];base+=V((x,-z,y))
    return base
for group,col in collections.items():
    offset=translation(group)
    for ob in col.objects:
        if ob.parent is None:
            ob.location+=offset
bpy.ops.wm.save_as_mainfile(filepath=str(OUT/'last-negative-cast.blend'),compress=True)
for group,col in collections.items():
    if group == 'hero':
        photographer.location -= translation(group)
        bpy.context.scene.frame_set(1)
        export_photographer(col, OUT/'hero.glb')
        continue
    bpy.ops.object.select_all(action='DESELECT')
    for ob in col.objects:ob.location-=translation(group);ob.select_set(True)
    bpy.context.view_layer.objects.active=col.objects[0];bpy.ops.object.join()
    ob=bpy.context.object;ob.name=group
    bpy.ops.export_scene.gltf(filepath=str(OUT/(group+'.glb')),export_format='GLB',use_selection=True,export_yup=True,export_animations=False,export_vertex_color='ACTIVE')
