"""Depth-tested held-out view validation of textured surfaces in ARKit metres."""
import argparse
import ctypes
import json
import pathlib
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
import trimesh

def load_asset(path):
    m=trimesh.load(path,force='mesh',process=False)
    mat=m.visual.material
    tex=(getattr(mat,'baseColorTexture',None) or mat.image).convert('RGB')
    return m,np.asarray(tex),np.ascontiguousarray(m.visual.uv,'f4'),np.ascontiguousarray(m.faces,'int32')

def draw(mesh,tex,uv,faces,w,h,K,pose,raster):
    xyz=(mesh.vertices-pose[:3,3])@pose[:3,:3]
    ph=xyz@K.T
    xy=np.ascontiguousarray(ph[:,:2]/np.maximum(.001,ph[:,2:]),'f4')
    depths=np.ascontiguousarray(xyz[:,2],'f4');z=np.full((h,w),np.inf,'f4'); rgb=np.full((h,w,3),240,'uint8')
    ptr=lambda a:ctypes.c_void_p(a.ctypes.data)
    raster(ptr(xy),ptr(depths),ptr(uv),ptr(faces),len(faces),ptr(tex),tex.shape[1],tex.shape[0],ptr(rgb),ptr(z),w,h)
    return rgb,np.isfinite(z)

def main():
    p=argparse.ArgumentParser();p.add_argument('calibration',type=pathlib.Path);p.add_argument('dest',type=pathlib.Path);p.add_argument('assets',nargs='+');a=p.parse_args()
    dest=a.dest;dest.mkdir(parents=True,exist_ok=True);lib=dest/'raster.dylib'
    subprocess.run(['cc','-O3','-shared','-fPIC',str(pathlib.Path(__file__).with_name('raster.c')),'-o',str(lib)],check=True)
    raster=ctypes.CDLL(str(lib.resolve())).raster
    ref=None; rows=[];report={}
    held=json.loads(a.calibration.read_text())[4::10]; reference_cloud=None
    for s in a.assets:
        f=pathlib.Path(s);m,tex,uv,faces=load_asset(f)
        points,_=trimesh.sample.sample_surface(m,120000,seed=20261207)
        if reference_cloud is None: reference_cloud=points
        forwards=cKDTree(reference_cloud).query(points)[0];backwards=cKDTree(points).query(reference_cloud)[0]
        measures=[]; sheet=[]
        for i,row in enumerate(held):
            root=a.calibration.parent
            mask=cv2.resize(cv2.imread(str(root/row['mask']),0),(480,360),interpolation=cv2.INTER_NEAREST)>127
            with Image.open(root/row['image']) as image:
                width, height = image.size
                target=np.array(image.convert('RGB').resize((480,360),Image.Resampling.LANCZOS))
            K=np.diag([480/width,360/height,1])@np.array(row['K']);pose=np.array(row['c2w'])
            pred,valid=draw(m,tex,uv,faces,480,360,K,pose,raster)
            _,ssim=structural_similarity(target,pred,channel_axis=-1,data_range=255,full=True)
            rmse=np.sqrt(((target.astype('float32')-pred)**2).mean(2)[mask].mean())
            measures.append(dict(source=row.get('source',row['image']),mask_coverage=float((valid&mask).sum()/mask.sum()),iou=float((valid&mask).sum()/(valid|mask).sum()),foreground_psnr_db=float(20*np.log10(255/rmse)),foreground_ssim=float(ssim[mask].mean())))
            if i in (0,3,7,11):
                sheet.append(np.vstack([target,pred]))
        Image.fromarray(np.hstack(sheet)).save(dest/(f.stem+'-comparison.jpg'),quality=88)
        agg={k:float(np.mean([v[k] for v in measures])) for k in measures[0] if k!='source'}
        report[f.stem]=dict(metrics=agg,per_view=measures,symmetric_surface_mean_m=float((forwards.mean()+backwards.mean())*.5),pred_to_reference_p95_m=float(np.percentile(forwards,95)),reference_to_pred_p95_m=float(np.percentile(backwards,95)),sample_points=120000)
        print(f.name,agg,flush=True)
    (dest/'metrics.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
