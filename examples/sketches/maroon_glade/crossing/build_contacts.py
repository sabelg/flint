"""Bake two-bone paw contacts into the original Blender rig. Run with blender -b -P."""
import bisect
import copy
import json
import math
import struct
from pathlib import Path

from mathutils import Matrix, Quaternion, Vector

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT/'maroon.glb').read_bytes()
size = struct.unpack_from('<I',source,12)[0]
gltf = json.loads(source[20:20+size])
data = bytearray(source[28+size:])
nodes = gltf['nodes']
indices = {node['name']:i for i,node in enumerate(nodes)}
parents = {child:i for i,node in enumerate(nodes) for child in node.get('children',[])}
order = []
def visit(i):
    order.append(i)
    for child in nodes[i].get('children',[]): visit(child)
for i in gltf['scenes'][0]['nodes']: visit(i)

def read(i):
    acc=gltf['accessors'][i]
    view=gltf['bufferViews'][acc['bufferView']]
    n={'SCALAR':1,'VEC3':3,'VEC4':4}[acc['type']]
    offset=view.get('byteOffset',0)+acc.get('byteOffset',0)
    return [struct.unpack_from('<'+'f'*n,data,offset+k*view.get('byteStride',n*4)) for k in range(acc['count'])]

def append(rows):
    n=len(rows[0])
    view=len(gltf['bufferViews'])
    index=len(gltf['accessors'])
    gltf['bufferViews'].append({'buffer':0,'byteOffset':len(data),'byteLength':len(rows)*n*4})
    for row in rows: data.extend(struct.pack('<'+'f'*n,*row))
    acc={'bufferView':view,'componentType':5126,'count':len(rows),'type':{1:'SCALAR',3:'VEC3',4:'VEC4'}[n]}
    if n==1: acc.update(min=[rows[0][0]],max=[rows[-1][0]])
    gltf['accessors'].append(acc)
    return index

def quat(v): return Quaternion((v[3],v[0],v[1],v[2]))
def as_xyzw(q): return [q.x,q.y,q.z,q.w]
def local_pose():
    return [[Vector(n.get('translation',[0,0,0])),quat(n.get('rotation',[0,0,0,1])),Vector(n.get('scale',[1,1,1]))] for n in nodes]

def worlds(pose):
    mats=[None]*len(nodes)
    for i in order:
        mat=Matrix.LocRotScale(*pose[i])
        mats[i]=mats[parents[i]]@mat if i in parents else mat
    return mats

def solve(pose,a,b,c,target):
    """Rotate two rigid segments in the authored elbow/knee plane; clamp unreachable targets."""
    mats=worlds(pose)
    origin,elbow,end=[mats[i].translation.copy() for i in (a,b,c)]
    upper=(elbow-origin).length
    lower=(end-elbow).length
    direction=(target-origin).normalized()
    reach=max(abs(upper-lower)+.0001,min((target-origin).length,upper+lower-.0001))
    tangent=elbow-origin
    tangent-=direction*tangent.dot(direction)
    tangent.normalize()
    length=(upper*upper+reach*reach-lower*lower)/(2*reach)
    bend=origin+direction*length+tangent*math.sqrt(max(0,upper*upper-length*length))
    goal=origin+direction*reach
    for joint,child,desired in [(a,b,bend),(b,c,goal)]:
        mats=worlds(pose)
        old=mats[child].translation-mats[joint].translation
        new=desired-mats[joint].translation
        change=old.normalized().rotation_difference(new.normalized())
        pose[joint][1]=mats[parents[joint]].to_quaternion().inverted()@change@mats[joint].to_quaternion()
    return (worlds(pose)[c].translation-target).length

def bake(authored, name, hand_width, walking, grade=None):
    channels=[]
    for ch in authored['channels']:
        sampler=authored['samplers'][ch['sampler']]
        path=ch['target']['path'];joint=ch['target']['node']
        mode=sampler.get('interpolation','LINEAR')
        vals=[Vector(v) for v in read(sampler['output'])]
        channels.append((joint,path,[v[0] for v in read(sampler['input'])],vals,mode))
    # One full stride takes 0.42s at the Glade's 4.8 m/s maximum walk speed.
    original_duration=max(times[-1] for _,_,times,_,_ in channels)
    duration=.42 if walking else original_duration
    edited={}
    errors=[]
    stance_errors=[]
    hips=[]
    for frame in range(49):
        phase=frame/48;time=original_duration*phase;pose=local_pose()
        for joint,path,times,frames,mode in channels:
            left=max(0,min(len(times)-2,bisect.bisect_right(times,time)-1))
            t=min(1,max(0,(time-times[left])/max(1e-9,times[left+1]-times[left]))) if len(times)>1 else 0
            b=min(left+1,len(times)-1)
            if mode=='CUBICSPLINE':
                dt=times[b]-times[left]
                raw=(frames[left*3+1]*(2*t**3-3*t*t+1)+frames[left*3+2]*((t**3-2*t*t+t)*dt)
                     +frames[b*3+1]*(-2*t**3+3*t*t)+frames[b*3]*((t**3-t*t)*dt))
                val=quat(raw).normalized() if path=='rotation' else raw
            elif path=='rotation':val=quat(frames[left]).slerp(quat(frames[b]),t if mode!='STEP' else 0)
            else:val=frames[left].lerp(frames[b],t if mode!='STEP' else 0)
            pose[joint][{'translation':0,'rotation':1,'scale':2}[path]]=val
        if grade:
            # A slight crouch keeps the downhill foot inside the two-link reach.
            hip=indices['Pelvis']
            parent=worlds(pose)[parents[hip]].to_3x3()
            pose[hip][0]+=parent.inverted()@Vector((0,-.13,0))
            hips.append(tuple(pose[hip][0]))
        changed=set()
        for sign,side in [(1,'L'),(-1,'R')]:
            if hand_width is not None:
                a,b,c=[indices[j+'.'+side] for j in ('UpperArm','Forearm','Hand')]
                goal=Vector((sign*hand_width/.68,(2.29 if hand_width<.19 else 2.40)/.68,-.09/.68))
                errors.append(solve(pose,a,b,c,goal)*.68);changed.update((a,b))
            if walking or grade:
                a,b,c=[indices[j+'.'+side] for j in ('Thigh','Shin','Foot')]
                u=(phase+(0 if sign>0 else .5))%1
                stance=.36;distance=4.8*duration*stance/.68
                if u<stance:
                    z=-.19+(u/stance-.5)*distance
                    y=.265
                else:
                    t=(u-stance)/(1-stance)
                    z=-.19+(.5-t*t*(3-2*t))*distance
                    y=.265+.235*math.sin(t*math.pi)**2
                if not walking: z,y=-.19,.265
                x=sign*.51
                if grade: y+=grade[0]*x+grade[1]*z
                target=Vector((x,y,z))
                solve(pose,a,b,c,target);changed.update((a,b))
                if grade and (not walking or u<stance):
                    ankle=worlds(pose)[c].translation
                    stance_errors.append(abs(ankle.y-(.265+grade[0]*ankle.x+grade[1]*ankle.z))*.68)
        for i in changed:
            q=pose[i][1]
            sequence=edited.setdefault(i,[])
            if sequence and quat(sequence[-1]).dot(q)<0:q.negate()
            sequence.append(as_xyzw(q))
    clip=copy.deepcopy(authored);clip['name']=name
    if walking:
        time_scale=duration/original_duration
        for sampler in clip['samplers']:
            sampler['input']=append([[v[0]*time_scale] for v in read(sampler['input'])])
            if sampler.get('interpolation')=='CUBICSPLINE':
                sampler['output']=append([[x/time_scale for x in row] if j%3!=1 else row
                                          for j,row in enumerate(read(sampler['output']))])
    clip['channels']=[ch for ch in clip['channels'] if not (ch['target']['node'] in edited and ch['target']['path']=='rotation')]
    times=append([[frame/48*duration] for frame in range(49)])
    if hips:
        clip['channels']=[ch for ch in clip['channels'] if ch['target']!={'node':indices['Pelvis'],'path':'translation'}]
        clip['channels'].append({'sampler':len(clip['samplers']),'target':{'node':indices['Pelvis'],'path':'translation'}})
        clip['samplers'].append({'input':times,'output':append(hips)})
    for i,sequence in sorted(edited.items()):
        clip['channels'].append({'sampler':len(clip['samplers']),'target':{'node':i,'path':'rotation'}})
        clip['samplers'].append({'input':times,'output':append(sequence)})
    if stance_errors:
        print(name,'max stance height error in metres:',round(max(stance_errors),3))
        assert max(stance_errors)<.02
    if errors:
        print(name,'max wrist error in metres:',round(max(errors),3))
        assert max(errors)<.12
    return clip
clips={c['name']:c for c in gltf['animations']}
for base in ('Maroon_Carry','Maroon_Carry_Walk'):
    for suffix,span in [('Narrow',.12),('Medium',.32),('Wide',.57)]:
        gltf['animations'].append(bake(clips[base],base+'_'+suffix,span,'Walk' in base))
gltf['animations'].append(bake(clips['Maroon_Walk'],'Maroon_Planted_Walk',None,True))
for label,gradient in [('South',(0,-.16)),('East',(.16,0)),('North',(0,.16)),('West',(-.16,0))]:
    for walking in (False,True):
        movement='Walk' if walking else 'Idle'
        gltf['animations'].append(bake(clips['Maroon_'+movement],'Maroon_Slope_'+movement+'_'+label,None,walking,gradient))
gltf['buffers'][0]['byteLength']=len(data)
def chunk(tag,raw,fill):
    raw=raw+fill*((-len(raw))%4)
    return struct.pack('<I4s',len(raw),tag)+raw
body=chunk(b'JSON',json.dumps(gltf,separators=(',',':')).encode(),b' ')+chunk(b'BIN\0',bytes(data),b'\0')
(ROOT/'crossing'/'maroon-contacts.glb').write_bytes(struct.pack('<4sII',b'glTF',2,12+len(body))+body)
