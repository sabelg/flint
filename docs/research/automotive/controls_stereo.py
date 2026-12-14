"""Independent calibrated RGB stereo control on 3DRealCar. Scanner is used only for evaluation."""
import itertools
import json
import time
from pathlib import Path
from types import SimpleNamespace
import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from controls_sfm import BASE, OUT, write_json

def load_view(folder,r):
    bgr=cv2.imread(str(folder/r["image"]))
    h,w=bgr.shape[:2];scale=.5
    image=cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    mask=cv2.resize(cv2.imread(str(folder/r["mask"]),0),image.shape[1::-1],interpolation=cv2.INTER_NEAREST)
    k=np.array(r["K"])*scale;k[2,2]=1.
    return SimpleNamespace(name=r["image"], image=image, mask=mask, k=k, pose=np.array(r["c2w"]))

def match(left,right):
    size=left.image.shape[1::-1]
    rel=np.linalg.inv(right.pose)@left.pose
    rl,rr,pl,pr,Q,_,_=cv2.stereoRectify(left.k,None,right.k,None,size,rel[:3,:3].copy(),rel[:3,3:4].copy(),alpha=0)
    if abs(pr[1,3])>abs(pr[0,3]): return
    def warp(v,R,P):
        xy=cv2.initUndistortRectifyMap(v.k,None,R,P,size,cv2.CV_32FC1)
        return cv2.remap(v.image,*xy,cv2.INTER_LINEAR),cv2.remap(v.mask,*xy,cv2.INTER_NEAREST)
    im,mask=warp(left,rl,pl);im2,mask2=warp(right,rr,pr)
    if np.mean(mask>127)<.05:return
    mind=0 if pr[0,3]<0 else -96
    def sg(x,y,d):
        matcher=cv2.StereoSGBM_create(minDisparity=d,numDisparities=96,blockSize=5,P1=200,P2=800,disp12MaxDiff=1,uniquenessRatio=10,speckleWindowSize=35,speckleRange=2)
        return matcher.compute(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY),cv2.cvtColor(y,cv2.COLOR_BGR2GRAY)).astype('f4')/16.
    disp=sg(im,im2,mind);inverse=sg(im2,im,-mind-96)
    y,x=np.indices(disp.shape);xr=np.rint(x-disp).astype('i4');inbounds=(xr>=0)&(xr<size[0]);ix=xr.clip(0,size[0]-1)
    good=inbounds&(mask>127)&(mask2[y,ix]>127)&(disp>mind-1)&(inverse[y,ix]>-mind-97)&(abs(disp+inverse[y,ix])<.9)&(abs(disp)>1.)
    xyz=cv2.reprojectImageTo3D(disp,Q)
    good &= (xyz[:,:,2]>1)&(xyz[:,:,2]<12)
    xyz[~np.isfinite(xyz)] = 0.0
    norm=np.cross(np.roll(xyz,-1,axis=1)-xyz,np.roll(xyz,-1,axis=0)-xyz)
    length=np.linalg.norm(norm,axis=2)
    good&=(length>1e-7)&(length<.03)&np.roll(good,-1,axis=1)&np.roll(good,-1,axis=0)
    p=xyz[good]; rgb=im[good][:,::-1]; n=norm[good]/length[good,None]
    n[np.einsum("ij,ij->i",p,n)>0]*=-1
    rot=left.pose[:3,:3]@rl.T
    return p@rot.T+left.pose[:3,3],rgb,n@rot.T


def main():
    cv2.setNumThreads(1); start=time.perf_counter()
    root=BASE/"experiments/capture-honda"; out=OUT/"honda-stereo";out.mkdir(exist_ok=True)
    captures=json.loads((root/"cameras.json").read_text())
    train=[load_view(root,r) for i,r in enumerate(captures) if i%10!=4]
    pairs=set()
    for i,v in enumerate(train):
        # A lateral baseline around 0.45m balances occlusion, precision and search width.
        distance=np.array([np.linalg.norm(v.pose[:3,3]-other.pose[:3,3]) for other in train])
        align=np.array([v.pose[:3,2]@other.pose[:3,2] for other in train])
        cost=abs(distance-.45)
        cost[(distance<.18)|(distance>.9)|(align<.90)]=np.inf
        for j in np.argsort(cost)[:2]:
            if np.isfinite(cost[j]):pairs.add(tuple(sorted([i,int(j)])))
    pair_support=[];voxels=[];voxel_size=.025
    for i,j in sorted(pairs):
        a,b=train[i],train[j]
        result=match(a,b)
        if result is None:continue
        p,rgb,n=result
        if not len(p):continue
        coords=np.rint(p/voxel_size).astype("i4")
        # Up to one observation per voxel per stereo pair.
        _,idx=np.unique(coords,axis=0,return_index=True)
        voxels.append(np.column_stack([coords[idx],p[idx],rgb[idx],n[idx]]))
        pair_support.append({"pair":[a.name,b.name],"rgb_samples":len(p),"voxels":len(idx)})
    all_points=np.concatenate(voxels); ids,inverse,supports=np.unique(all_points[:,:3].astype('i4'),axis=0,return_inverse=True,return_counts=True)
    total=np.stack([np.bincount(inverse,weights=col)/supports for col in all_points[:,3:].T],axis=1)
    good=supports>=3
    coords=total[good,:3];colors=np.rint(total[good,3:6]).astype('u1');normals=total[good,6:]
    # A noisy stereo return outside many foreground outlines cannot be trusted.
    votes=np.zeros(len(coords));vis=np.zeros(len(coords))
    for v in train:
        p=(coords-v.pose[:3,3])@v.pose[:3,:3];uv=p@v.k.T;xy=np.rint(uv[:,:2]/p[:,2:]).astype('i4')
        x,y=xy.T;valid=(p[:,2]>0)&(x>=0)&(y>=0)&(x<v.mask.shape[1])&(y<v.mask.shape[0])
        votes[valid]+=v.mask[y[valid],x[valid]]>127;vis+=valid
    accepted=(votes>=.92*np.maximum(1,vis))&(vis>=12)&(np.linalg.norm(normals,axis=1)>.3)
    coords=coords[accepted];colors=colors[accepted];normals=normals[accepted];normals/=np.linalg.norm(normals,axis=1,keepdims=True)
    ply=out/"rgb-stereo.ply"; records=np.empty(len(coords),dtype=[(x,"<f4") for x in ("x","y","z","nx","ny","nz")]+[(x,"u1") for x in ("red","green","blue")])
    for key,col in zip(records.dtype.names,np.column_stack([coords,normals,colors]).T):records[key]=col
    header=f"ply\nformat binary_little_endian 1.0\nelement vertex {len(coords)}\n"+''.join(f'property float {s}\n' for s in records.dtype.names[:6])+''.join(f'property uchar {s}\n' for s in records.dtype.names[6:])+"end_header\n"
    with ply.open('wb') as f:f.write(header.encode());records.tofile(f)
    seconds=time.perf_counter()-start
    ref=trimesh.load_scene(BASE/"public/visuals/realcar/scan.glb").to_geometry()
    refpts,_=trimesh.sample.sample_surface(ref,150000,seed=6)
    pred_to=cKDTree(refpts).query(coords)[0];ref_to=cKDTree(coords).query(refpts)[0]
    stats={"training_images":[v.name for v in train],"reserved_names":[r['image'] for i,r in enumerate(captures) if i%10==4],"stereo_pairs":pair_support,"pipeline":"OpenCV CPU SGBM, bidirectional disparity consistency <0.9px, 480x360, 2.5cm voxels, >=3 supporting pairs and agreement with >=92% visible training silhouettes; only RGB, masks, scanner cameras used as inputs","seconds":seconds,"oriented_points":len(coords),"heldout_not_used":True,"evaluation_reference":"published masked scanner mesh in same ARKit world, 150000 area-weighted samples; nearest sampled point, unsigned; not solid-volume accuracy","precision_within_5cm":np.mean(pred_to<=.05),"area_recall_within_5cm":np.mean(ref_to<=.05),"point_to_reference_median_m":np.median(pred_to),"reference_to_point_median_m":np.median(ref_to)}
    write_json(out/"result.json",stats)
    print({k:v for k,v in stats.items() if k not in ['training_images','reserved_names','stereo_pairs']})
if __name__=="__main__":main()
