"""Compare foreground rays with and without scanner triangle cropping. Run after tools/automotive/validate_surface.py has compiled its rasterizer in experiments/realcar/validation."""
import pathlib,sys,numpy as np,json,ctypes
import cv2
from validate_surface import load_asset,draw
from realcar_import_scan import read_obj, export
raw=pathlib.Path('experiments/realcar/2024_09_26_09_10_53');dest=pathlib.Path('experiments/realcar/validation'); ref=dest/'original_scene.glb'
xyz,uv,f=read_obj(raw/'textured_output.obj')
export(xyz,uv,f,(raw/'textured_output.jpg').read_bytes(),ref)
raster=ctypes.CDLL(str((dest/'raster.dylib').resolve())).raster
base=pathlib.Path('experiments/capture-honda');data=json.loads((base/'cameras.json').read_text())[4::10]
ms=[load_asset(x) for x in [ref,pathlib.Path('public/visuals/realcar/scan.glb')]]
records=[]
for row in data:
 mask=cv2.resize(cv2.imread(str(base/row['mask']),0),(480,360),interpolation=cv2.INTER_NEAREST)>127
 K=np.diag([.5,.5,1])@np.array(row['K']);p=np.array(row['c2w'])
 rgb_full,full=draw(*ms[0],480,360,K,p,raster)
 rgb_cropped,crop=draw(*ms[1],480,360,K,p,raster)
 # Native no-triangle holes are a lower bound: views through the car onto the ground still have hits.
 k=int(mask.sum());records.append(dict(source=row['source'],mask=k,no_triangle_original=int((mask&~full).sum()),lost_original_hits=int((mask&full&~crop).sum())))
summary={'reference_faces':len(f),'views':records,'empty_native_rays_fraction':sum(x['no_triangle_original'] for x in records)/sum(x['mask'] for x in records),'removed_ray_fraction':sum(x['lost_original_hits'] for x in records)/sum(x['mask'] for x in records)}
(dest/'native-gaps.json').write_text(json.dumps(summary,indent=2));print({k:v for k,v in summary.items() if k!='views'})
