"""Calibrated visual hull and multi-view photographic texture, in capture coordinates.

Input cameras.json is a list of {image,mask,K,c2w} (OpenCV: +z forward,
+y down). Paths are relative to cameras.json, RGB and mask share dimensions.
No reference geometry is read. Background pixels are zero.
"""
import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage
from skimage.measure import marching_cubes


class View:
    def __init__(self, root, record):
        self.name = record['image']
        self.path = root / self.name
        self.K = np.asarray(record['K'], dtype=np.float32)
        self.pose = np.asarray(record['c2w'], dtype=np.float32)
        self.center = self.pose[:3, 3]
        self.mask = cv2.imread(str(root / record['mask']), cv2.IMREAD_GRAYSCALE)
        if self.mask is None:
            raise ValueError(record['mask'])
        self.h, self.w = self.mask.shape
        self.proj = self.K @ np.linalg.inv(self.pose)[:3]
        binary = (self.mask > 127).astype('uint8')
        self.sdf = cv2.distanceTransform(binary, cv2.DIST_L2, 3) - cv2.distanceTransform(1-binary, cv2.DIST_L2, 3)

    def project(self, xyz):
        h = xyz @ self.proj[:, :3].T + self.proj[:, 3]
        z = h[:, 2]
        return h[:, :2] / np.maximum(z[:, None], .001), z

    def sample(self, pts):
        uv, z = self.project(pts)
        x, y = np.rint(uv).astype(int).T
        valid = (z > 0) & (x >= 0) & (y >= 0) & (x < self.w) & (y < self.h)
        d = self.sdf[np.clip(y, 0, self.h-1), np.clip(x, 0, self.w-1)]
        return d, valid


def estimate_center(views):
    rays, eyes = [], []
    for v in views:
        y, x = np.nonzero(v.mask > 127)
        if len(x) == 0:
            continue
        ray = v.pose[:3, :3] @ np.linalg.solve(v.K, [np.mean(x), np.mean(y), 1])
        rays.append(ray / np.linalg.norm(ray))
        eyes.append(v.center)
    planes = np.eye(3) - np.einsum('ij,ik->ijk', rays, rays)
    return np.linalg.lstsq(planes.sum(0), np.einsum('nij,nj->i', planes, eyes), rcond=None)[0]


def choose(views, n, center):
    if n >= len(views):
        return views
    # Farthest direction from previous selections, including elevation.
    rays = np.array([v.center-center for v in views])
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    used = [0]
    similarity = rays @ rays[0]
    while len(used) < n:
        i = np.argmin(similarity)
        used.append(i)
        similarity = np.maximum(similarity, rays @ rays[i])
        similarity[used] = 2
    return [views[i] for i in used]


def carve(views, low, high, step):
    axes = [np.arange(a, b+step, step, dtype=np.float32) for a, b in zip(low, high)]
    shape = tuple(map(len, axes))
    field = np.empty(shape, np.float32)
    for i in range(shape[0]):
        points = np.stack(np.meshgrid(axes[0][i:i+1], axes[1], axes[2], indexing='ij'), -1).reshape(-1, 3)
        observed = np.zeros(len(points), 'int16')
        votes = np.zeros(len(points), 'float32')
        for v in views:
            d, seen = v.sample(points)
            observed += seen
            votes += seen * np.clip(.5+d/4, 0, 1)
        field[i] = np.where(observed >= min(len(views), max(3,len(views)//5)), votes/np.maximum(1,observed), 0).reshape(shape[1:])
    threshold = 1 - max(.055,.4/len(views))
    occupancy = field > threshold
    labels, count = ndimage.label(occupancy)
    if not count:
        raise ValueError('No mutually consistent calibrated silhouettes')
    component = labels == np.argmax(np.bincount(labels.ravel())[1:])+1
    # Signed distance smooths quantization at the chosen voxel size.
    distance = ndimage.distance_transform_edt(component) - ndimage.distance_transform_edt(~component)
    smooth = np.pad(ndimage.gaussian_filter(distance, .85), 1, constant_values=-2)
    verts, faces, _, _ = marching_cubes(smooth.astype('float32'), 0, allow_degenerate=False)
    mesh = trimesh.Trimesh((verts-1)*step+low, faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def texture(mesh, views, out):
    # Compact source-image atlas. Assign each triangle one view using projection,
    # silhouette distance and surface orientation. Pixel colors remain unaltered.
    size = 4096
    cols = math.ceil(math.sqrt(len(views)))
    tile = size // cols
    atlas = Image.new('RGB', (size,size), (80,80,80))
    centers = mesh.triangles_center.astype('float32')
    scores = []
    placements = []
    for i,v in enumerate(views):
        img = Image.open(v.path).convert('RGB')
        img.thumbnail((tile-4,tile-4))
        x, y = (i%cols)*tile+2,(i//cols)*tile+2
        atlas.paste(img,(x,y))
        placements.append((x,y,img.width/v.w,img.height/v.h))
        ray = v.center-centers
        dist = np.linalg.norm(ray,axis=1)
        facing = np.sum(mesh.face_normals * ray, axis=1) / np.maximum(dist,.001)
        d, valid = v.sample(centers)
        scores.append(facing - .05*np.log(np.maximum(dist,.01)) - .5*np.clip(1-d/10,0,2) - 5*(~valid))
    best = np.argmax(scores,axis=0)
    uv = np.empty((len(best),3,2), np.float32)
    for i, v in enumerate(views):
        ids = best==i
        if ids.any():
            coord,_ = v.project(mesh.triangles[ids].reshape(-1,3))
            x,y,sx,sy=placements[i]
            coord = np.clip(coord,[0,0],[v.w-1,v.h-1])*[sx,sy]+[x+.5,y+.5]
            uv[ids] = coord.reshape(-1,3,2)/size
    uv[:,:,1] = 1-uv[:,:,1]
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=atlas, metallicFactor=0, roughnessFactor=1)
    atlas.format='JPEG'
    material = trimesh.visual.TextureVisuals(uv=uv.reshape(-1,2), material=mat)
    soup=trimesh.Trimesh(mesh.triangles.reshape(-1,3),np.arange(len(best)*3).reshape(-1,3),
                         vertex_normals=mesh.vertex_normals[mesh.faces].reshape(-1,3),visual=material,process=False)
    out.write_bytes(soup.export(file_type='glb'))
    return best


def evaluate(mesh, held):
    result = []
    for v in held:
        uv,z = v.project(mesh.vertices)
        scale = min(1,480/v.w)
        shape=(round(v.h*scale),round(v.w*scale))
        output = np.zeros(shape, np.uint8)
        triangles = np.rint(uv[mesh.faces]*scale).astype(np.int32)
        for t in triangles[(z[mesh.faces]>0).all(1)]:
            cv2.fillConvexPoly(output,t,255)
        mask=cv2.resize(v.mask,shape[::-1],interpolation=cv2.INTER_NEAREST)>127
        visible=output>0
        result.append({'image':v.name,'iou':float((mask&visible).sum()/max(1,(mask|visible).sum()))})
    return result


def reconstruct(source, dest, counts):
    dest.mkdir(parents=True, exist_ok=True)
    frames = [View(source.parent,r) for r in json.loads(source.read_text())]
    # Fixed holdout stratified in capture order, never used for geometry or texturing.
    held = frames[4::10]
    train = [v for v in frames if v not in held]
    center=estimate_center(train)
    for n in dict.fromkeys(min(i,len(train)) for i in counts):
        out=dest / str(n)
        out.mkdir(exist_ok=True)
        if (out/'metrics.json').exists():
            continue
        start=time.perf_counter()
        chosen=choose(train,n,center)
        approximate=carve(chosen,center-3.5,center+3.5,.13)
        low, high = approximate.bounds
        mesh=carve(chosen,low-.18,high+.18,.035)
        mesh.export(out/'hull.ply')
        texture(mesh,choose(chosen,24,center),out/'photo.glb')
        tests=evaluate(mesh,held)
        report={'input':str(source),'method':'calibrated silhouette carving and multi-view texture projection',
                'training':[v.name for v in chosen],'held_out':tests,'triangles':len(mesh.faces),'bounds':mesh.bounds.tolist(),
                'mean_held_out_iou':float(np.mean([x['iou'] for x in tests])),'seconds':round(time.perf_counter()-start,2),
                'bytes':(out/'photo.glb').stat().st_size}
        (out/'metrics.json').write_text(json.dumps(report,indent=2))
        print(n,len(mesh.faces),report['mean_held_out_iou'],report['seconds'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    parser.add_argument('--counts',nargs='+',type=int,default=[6,12,24,48,96,100000])
    args=parser.parse_args()
    reconstruct(args.source,args.dest,args.counts)
