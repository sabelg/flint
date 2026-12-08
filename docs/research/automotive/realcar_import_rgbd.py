"""Fuse calibrated iPhone LiDAR and RGB on CPU. All selected rays are real observations."""
import argparse
import hashlib
import json
import os
import pathlib
import resource
import sys
import time

import cv2
import numpy as np
import trimesh
from scipy import ndimage
from skimage.measure import marching_cubes

from surface import View, choose, estimate_center, evaluate, texture

def read_depth(view, raw):
    name=pathlib.Path(view.name).stem.replace('frame_','')
    depth=cv2.imread(str(raw/('depth_'+name+'.png')),cv2.IMREAD_UNCHANGED).astype('float32')/1000
    confidence=cv2.imread(str(raw/('conf_'+name+'.png')),cv2.IMREAD_UNCHANGED)
    mask=cv2.resize(view.mask,(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_NEAREST)>128
    return depth,(confidence>=1)&mask&(depth>.1)&(depth<9)

def bounds(views, maps):
    points=[]
    for view,(depth,valid) in zip(views,maps):
        y,x=np.nonzero(valid)
        x,y=x[::20],y[::20]
        u=np.column_stack(((x+.5)*view.w/depth.shape[1]-.5,(y+.5)*view.h/depth.shape[0]-.5,np.ones_like(x)))
        cam=(u@np.linalg.inv(view.K).T)*depth[y,x,None]
        points.append(cam@view.pose[:3,:3].T+view.center)
    cloud=np.concatenate(points)
    return np.quantile(cloud,[.01,.99],axis=0)+np.array([[-.22],[.22]])

def fusion(views, maps, step):
    low,high=bounds(views,maps); axes=[np.arange(l,h+step,step,dtype=np.float32) for l,h in zip(low,high)]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1)
    volshape=grid.shape[:-1]; xyz=grid.reshape(-1,3)
    acc=np.zeros(len(xyz),'float32'); weights=acc.copy();trunc=.09
    for v,(depth,valid_depth) in zip(views,maps):
        uv,z=v.project(xyz);h,w=depth.shape
        x,y=np.floor((uv+.5)*[w/v.w,h/v.h]).astype('int32').T
        valid=(z>.1)&(x>=0)&(x<w)&(y>=0)&(y<h)
        x=np.clip(x,0,w-1);y=np.clip(y,0,h-1)
        delta=depth[y,x]-z
        use=valid&valid_depth[y,x]&(delta>=-trunc)
        wgt=use*np.maximum(.05,np.minimum(1,1+delta/trunc))
        acc+=wgt*np.clip(delta/trunc,-1,1);weights+=wgt
    keep=weights>=3
    field=np.where(keep,acc/np.maximum(weights,1),1).reshape(volshape)
    field=ndimage.gaussian_filter(field,.6)
    verts,faces,_,_=marching_cubes(field,0,mask=ndimage.binary_erosion(keep.reshape(volshape)),allow_degenerate=False)
    mesh=trimesh.Trimesh(vertices=low+verts*step,faces=faces,process=True)
    # Keep the exterior component supported by the largest captured surface.
    pieces=mesh.split(only_watertight=False)
    mesh=max(pieces,key=lambda m:m.area)
    # marching cubes low-valued interior; trimesh normals may point inward.
    if mesh.volume<0:mesh.invert()
    return mesh,volshape

def main():
    p=argparse.ArgumentParser();p.add_argument('raw',type=pathlib.Path);p.add_argument('calibration',type=pathlib.Path);p.add_argument('dest',type=pathlib.Path);p.add_argument('--step',type=float,default=.03)
    a=p.parse_args();start=time.perf_counter()
    frames=[View(a.calibration.parent,r) for r in json.loads(a.calibration.read_text())]
    if len(frames)<48:raise ValueError('Incomplete capture calibration')
    held=frames[4::10]; train=[v for v in frames if v not in held]
    maps=[read_depth(v,a.raw) for v in train]
    mesh,volshape=fusion(train,maps,a.step)
    a.dest.mkdir(parents=True,exist_ok=True);mesh.export(a.dest/'rgbd.ply')
    texture(mesh,choose(train,24,estimate_center(train)),a.dest/'rgbd.glb')
    tests=evaluate(mesh,held)
    report=dict(method='projective TSDF on native LiDAR depths and camera poses with photographic atlas',depth_mm=True,training=[v.name for v in train],heldout=tests,mean_silhouette_iou=np.mean([x['iou'] for x in tests]),grid=[int(i) for i in volshape],voxel_metres=a.step,triangles=len(mesh.faces),bounds=mesh.bounds.tolist(),seconds=time.perf_counter()-start,process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,bytes=(a.dest/'rgbd.glb').stat().st_size)
    (a.dest/'rgbd-report.json').write_text(json.dumps(report,indent=2))
    print({k:v for k,v in report.items() if k not in ['training','heldout']},flush=True)
if __name__=='__main__':main()
