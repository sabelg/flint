"""Build the far ridgelines from Badwater Basin elevation samples (Terrarium/USGS)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--cache',type=Path,default=Path.home()/'.cache'/'flint-terrarium')
cache=parser.parse_args().cache
cache.mkdir(parents=True,exist_ok=True)
z=11
lon,lat=-116.830,36.25
center=np.array([(lon+180)/360,(1-math.asinh(math.tan(math.radians(lat)))/math.pi)/2])*2**z
x0,y0=np.floor(center).astype(int)-1
def tile(offset):
    i,j=offset
    x,y=x0+i,y0+j
    f=cache/f'{z}-{x}-{y}.png'
    if not f.exists():
        with urlopen(f'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png',timeout=40) as r:
            f.write_bytes(r.read())
    return i,j,np.asarray(Image.open(f).convert('RGB'),dtype=float)

dem=np.empty((768,768))
with ThreadPoolExecutor(max_workers=6) as pool:
    for i,j,p in pool.map(tile,[(i,j) for j in range(3) for i in range(3)]):
        dem[j*256:(j+1)*256,i*256:(i+1)*256]=p[:,:,0]*256+p[:,:,1]+p[:,:,2]/256-32768
cx,cz=(center-[x0,y0])*256
def field(x,z):
    # 0.56 samples per world unit. Retain the topography beyond the city's salt works.
    px=np.clip(cx+x*.56,0,766.99);pz=np.clip(cz+z*.56,0,766.99)
    ix=px.astype(int);iz=pz.astype(int);fx=px-ix;fz=pz-iz
    h=((1-fx)*dem[iz,ix]+fx*dem[iz,ix+1])*(1-fz)+((1-fx)*dem[iz+1,ix]+fx*dem[iz+1,ix+1])*fz
    r=np.hypot(x,z)
    f=np.clip((r-180)/95,0,1)
    return np.maximum(0,h+84)*.026*f*f*(3-2*f)-1.65
def sample(n):
    axis=np.linspace(-525,525,n)
    return np.meshgrid(axis,axis)
x,zcoord=sample(161);y=field(x,zcoord)
dz,dx=np.gradient(y,1050/160,1050/160)
normal=np.stack((-dx,np.ones_like(x),-dz),axis=-1)
normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
pos=np.stack([x,y,zcoord],axis=-1)
uv=np.stack([x/1050+.5,zcoord/1050+.5],axis=-1)
indices=[]
for j in range(160):
    for i in range(160):
        if y[j:j+2,i:i+2].max()<-.37:continue
        k=j*161+i
        indices.extend([k,k+161,k+1,k+1,k+161,k+162])
# Bake fine erosion and alluvial coloration from the high resolution source.
x,zcoord=sample(1024);h=field(x,zcoord)
dz,dx=np.gradient(h,1050/1023,1050/1023)
slope=np.hypot(dx,dz)
t=np.clip((h+1.0)/18+.45*slope,0,1)
bands=.5+.5*np.sin(h*1.1+2.5*np.sin(x*.023+zcoord*.016))
light=np.clip((-.48*dx-.50*dz+1)/np.sqrt(1+slope*slope),.58,1.3)
low=np.array([222,212,199]);high=np.array([164,154,151])
rgb=(low+(high-low)*t[:,:,None])*((.78+.22*light)+.035*(bands-.5))[:,:,None]
im=Image.fromarray(np.clip(rgb,0,255).astype('uint8'))
jpg=BytesIO();im.save(jpg,'JPEG',quality=88)
data=bytearray();views=[];access=[]
def view(b):
    data.extend(bytes((-len(data))%4));v=len(views)
    views.append(dict(buffer=0,byteOffset=len(data),byteLength=len(b)));data.extend(b);return v
def acc(arr,dtype,kind,components,ctype,bounds=False):
    a=np.asarray(arr,dtype=dtype).reshape(-1,components)
    fields=dict(bufferView=view(a.tobytes()),componentType=ctype,count=len(a),type=kind)
    if bounds:fields.update(min=a.min(0).tolist(),max=a.max(0).tolist())
    access.append(fields);return len(access)-1
attrs={'POSITION':acc(pos,'<f4','VEC3',3,5126,True),'NORMAL':acc(normal,'<f4','VEC3',3,5126),'TEXCOORD_0':acc(uv,'<f4','VEC2',2,5126)}
idx=acc(indices,'<u2','SCALAR',1,5123)
image=view(jpg.getvalue());data.extend(bytes((-len(data))%4))
doc=dict(asset=dict(version='2.0'),scenes=[dict(nodes=[0])],scene=0,nodes=[dict(mesh=0,name='Alluvial fans and ridgelines')],meshes=[dict(primitives=[dict(attributes=attrs,indices=idx,material=0)])],materials=[dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=0),roughnessFactor=.97,metallicFactor=0),emissiveFactor=[.13,.14,.16])],textures=[dict(source=0)],images=[dict(bufferView=image,mimeType='image/jpeg')],buffers=[dict(byteLength=len(data))],bufferViews=views,accessors=access)
blob=json.dumps(doc,separators=(',',':')).encode();blob+=b' '*((-len(blob))%4)
(HERE/'escarpment.glb').write_bytes(struct.pack('<4sIIII',b'glTF',2,28+len(blob)+len(data),len(blob),0x4e4f534a)+blob+struct.pack('<II',len(data),0x004e4942)+data)
