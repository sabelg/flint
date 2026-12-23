"""Convert 3DRealCar's textured scanner OBJ to a metre-scale glTF in ARKit space.

Only remove scanner triangles voted outside the foreground by multiple captured
views. Preserve the original positions, native atlas bytes, UV seams and winding.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import cv2
import numpy as np
from PIL import Image

ID='2024_09_26_09_10_53'
ROOT=pathlib.Path.cwd()

def read_obj(path):
    positions=[]; uvs=[]; corners=[]
    with path.open() as f:
        for line in f:
            if line.startswith('v '):positions.append(line.split()[1:4])
            elif line.startswith('vt '):uvs.append(line.split()[1:3])
            elif line.startswith('f '):
                face=[[int(s)-1 for s in corner.split('/')[:2]] for corner in line.split()[1:]]
                if len(face)!=3:raise ValueError('Expected scanner triangles')
                corners.extend(face)
    return np.array(positions,'f4'),np.array(uvs,'f4'),np.array(corners).reshape(-1,3,2)

def vehicle_faces(centers,source,mask_dir):
    paths=sorted(mask_dir.glob('frame_*.png'))
    samples=[paths[i] for i in np.linspace(0,len(paths)-1,min(len(paths),60),dtype=int)]
    if len(samples)<12:raise ValueError('At least twelve calibrated vehicle masks required')
    votes=np.zeros(len(centers)); seen=votes.copy()
    for maskfile in samples:
        mask=cv2.imread(str(maskfile),cv2.IMREAD_GRAYSCALE)
        meta=json.loads((source/(maskfile.stem+'.json')).read_text())
        with Image.open(source/(maskfile.stem+'.jpg')) as photo:w,h=photo.size
        K=np.diag([mask.shape[1]/w,mask.shape[0]/h,1])@np.array(meta['intrinsics']).reshape(3,3)
        pose=np.array(meta['cameraPoseARFrame']).reshape(4,4)@np.diag([1,-1,-1,1])
        xyz=(centers-pose[:3,3])@pose[:3,:3]
        pixels=xyz@K.T
        uv=np.rint(pixels[:,:2]/np.maximum(1e-7,pixels[:,2:3])).astype('int64');x,y=uv.T
        valid=(xyz[:,2]>.1)&(x>=0)&(x<mask.shape[1])&(y>=0)&(y<mask.shape[0])
        seen+=valid;votes[valid]+=(mask[y[valid],x[valid]]>127)
    return (seen>=10)&(votes>=.72*seen), [p.stem for p in samples]

def export(positions,texc,faces,jpeg,target):
    # Compute smooth normals on physical positions so UV seam duplication does not create hard edges.
    refs,indices=np.unique(faces.reshape(-1,2),axis=0,return_inverse=True)
    xyz=np.ascontiguousarray(positions[refs[:,0]],dtype='<f4')
    uv=texc[refs[:,1]].copy(); uv[:,1]=1-uv[:,1]
    tris=indices.reshape(-1,3); a,b,c=xyz[tris].transpose(1,0,2)
    area=np.cross(b-a,c-a)
    normals=np.zeros_like(positions)
    for k in range(3):np.add.at(normals,faces[:,k,0],area)
    normals=normals[refs[:,0]]; normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-9)
    arrays=[xyz.tobytes(),normals.astype('<f4').tobytes(),uv.astype('<f4').tobytes(),indices.astype('<u4').tobytes(),jpeg]
    buffer=bytearray(); views=[]
    for i,data in enumerate(arrays):
        buffer.extend(bytes((-len(buffer))%4)); view=dict(buffer=0,byteOffset=len(buffer),byteLength=len(data))
        if i<4:view['target']=34963 if i==3 else 34962
        views.append(view);buffer.extend(data)
    doc=dict(asset={'version':'2.0','generator':'Flint Automotive scanner import','copyright':'3DRealCar, Xiaobiao Du et al., Apache-2.0'},scenes=[{'nodes':[0]}],scene=0,nodes=[{'mesh':0,'name':'3DRealCar exterior'}],
        meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0}]}],
        accessors=[dict(bufferView=i,componentType=5125 if i==3 else 5126,count=len(indices) if i==3 else len(xyz),type=t) for i,t in enumerate(('VEC3','VEC3','VEC2','SCALAR'))],
        bufferViews=views,buffers=[dict(byteLength=len(buffer))],textures=[{'source':0}],images=[{'bufferView':4,'mimeType':'image/jpeg'}],
        materials=[{'name':'Photographic atlas','doubleSided':True,'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicFactor':0,'roughnessFactor':1}}])
    bounds=[xyz.min(0).tolist(),xyz.max(0).tolist()]; doc['accessors'][0].update(min=bounds[0],max=bounds[1])
    j=json.dumps(doc,separators=(',',':')).encode(); j+=b' '*((-len(j))%4);buffer.extend(bytes((-len(buffer))%4))
    target.write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(j)+len(buffer),len(j),0x4e4f534a)+j+struct.pack('<II',len(buffer),0x004e4942)+buffer)
    return dict(vertices=len(xyz),triangles=len(tris),bounds=bounds,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=pathlib.Path);parser.add_argument('masks',type=pathlib.Path);parser.add_argument('out',type=pathlib.Path)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    p,uv,faces=read_obj(args.source/'textured_output.obj')
    keep,views=vehicle_faces(p[faces[:,:,0]].mean(1),args.source,args.masks)
    if keep.sum()<1000:raise ValueError('Insufficient verified foreground geometry')
    jpeg=(args.source/'textured_output.jpg').read_bytes()
    info=export(p,uv,faces[keep],jpeg,args.out/'scan.glb')
    info.update(capture=ID, kind='scanner-reference', source='3DRealCar HQ200',license='Apache-2.0',subject='SUV blanca, vehículo de control',
                source_url='https://xiaobiaodu.github.io/3drealcar/download.html', archive='HQ200.zip', archive_scene='HQ200/2024_09_26_09_10_53_anonymous _suv/', attribution='Xiaobiao Du et al., ICCV 2025', license_file='APACHE-2.0.txt', modifications_file='NOTICE.txt', source_faces=len(faces),mask_frames=views,space='ARKit world, metres, +Y up, identity transform',
                atlas_sha256=hashlib.sha256(jpeg).hexdigest(),
                inputs={k:hashlib.sha256((args.source/k).read_bytes()).hexdigest() for k in ('textured_output.obj','textured_output.mtl','export.obj','export_refined.obj')})
    (args.out/'scan-manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:info[k] for k in ('vertices','triangles','bounds','bytes','sha256')}))
if __name__=='__main__':main()
