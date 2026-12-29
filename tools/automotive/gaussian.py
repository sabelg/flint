"""Prepare and train calibrated, degree-zero Gaussian splats natively with Brush 0.3.

The seed PLY is sampled only from our training-view visual hull. Held-out frames
are used exclusively in transforms_test and when reporting image-space errors.
"""
import argparse
import hashlib
import json
import subprocess
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import trimesh
from PIL import Image
from skimage.metrics import structural_similarity

from surface import View


def prepare(cameras, hull, dest, resolution, hull_views_only=False):
    records = json.loads(cameras.read_text())
    held = {v['image'] for v in records[4::10]}
    training = json.loads((hull.parent / 'metrics.json').read_text())['training']
    if held.intersection(training) or not set(training) <= {r['image'] for r in records}:
        raise ValueError('Seed mesh training provenance conflicts with capture split.')
    data = dest / 'data'
    images = data / 'rgba'
    images.mkdir(parents=True, exist_ok=True)
    train, test = [], []
    for rec in records:
        if hull_views_only and rec['image'] not in held and rec['image'] not in training:
            continue
        rgb = Image.open(cameras.parent / rec['image']).convert('RGB')
        rgb.putalpha(Image.open(cameras.parent / rec['mask']).convert('L'))
        w, h = rgb.size
        rgb.thumbnail((resolution,resolution), Image.Resampling.LANCZOS)
        stem = Path(rec['image']).stem
        rgb.save(images / (stem+'.png'), compress_level=1)
        sx, sy = rgb.width/w, rgb.height/h
        k = np.array(rec['K'])
        frame = dict(file_path='rgba/'+stem+'.png', w=rgb.width,h=rgb.height,
                     fl_x=k[0,0]*sx,fl_y=k[1,1]*sy,cx=k[0,2]*sx,cy=k[1,2]*sy,
                     transform_matrix=(np.array(rec['c2w']) @ np.diag([1,-1,-1,1])).tolist())
        (test if rec['image'] in held else train).append(frame)
    mesh = trimesh.load(hull, process=False)
    points, faces = trimesh.sample.sample_surface(mesh, 16000, seed=42)
    normals = mesh.face_normals[faces]
    scores = np.full(len(points), -np.inf)
    colors = np.zeros((len(points),3),np.uint8)
    for rec in records:
        if rec['image'] not in training:
            continue
        view = View(cameras.parent,rec)
        uv, z = view.project(points)
        x,y = np.rint(uv).astype(int).T
        x, y = np.clip(x,0,view.w-1), np.clip(y,0,view.h-1)
        d, valid = view.sample(points)
        rays = view.center-points
        score = np.sum(rays * normals,axis=1)/np.maximum(.001,np.linalg.norm(rays,axis=1)) - .5*np.clip(1-d/10,0,2)
        use = valid & (score > scores)
        image = np.asarray(Image.open(view.path).convert('RGB'))
        colors[use] = image[y[use],x[use]]
        scores[use] = score[use]
    cloud = trimesh.points.PointCloud(points,colors)
    cloud.export(data/'seed.ply')
    for name,frames in [('train',train),('test',test)]:
        scene={'frames':frames}
        if name == 'train':
            scene['ply_file_path']='seed.ply'
        (data/f'transforms_{name}.json').write_text(json.dumps(scene))
    report=dict(train=[f['file_path'] for f in train],held_out=[f['file_path'] for f in test],
                resolution=resolution,seed_points=len(points),seed_hull_sha256=hashlib.sha256(hull.read_bytes()).hexdigest(),
                capture_sha256=hashlib.sha256(cameras.read_bytes()).hexdigest(),seed_hull_training=training)
    (dest/'split.json').write_text(json.dumps(report,indent=2))


def train(dest, brush, steps, max_splats, prefix='capture'):
    if not prefix or Path(prefix).name != prefix or '{' in prefix or '}' in prefix:
        raise ValueError('Use a plain checkpoint prefix.')
    out = (dest/'exports').resolve()
    out.mkdir(exist_ok=True)
    cmd = [str(brush.resolve()),str((dest/'data').resolve()),
           '--total-steps',str(steps),'--max-resolution',str(json.loads((dest/'split.json').read_text())['resolution']),
           '--sh-degree','0','--seed','42','--max-splats',str(max_splats),'--refine-every','100',
           '--export-every','500','--eval-every','500','--eval-save-to-disk','--export-path',str(out),
           '--export-name',prefix+'_{iter}.ply']
    # Darwin's time -l records footprint and RSS. Other platforms still record elapsed time.
    if platform.system() == 'Darwin':
        cmd=['/usr/bin/time','-l',*cmd]
    started=time.monotonic()
    (dest/'command.json').write_text(json.dumps(cmd))
    with (dest/'brush.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    (dest/'timing.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-started}))


def export(ply, out, harmonics=None):
    mesh = trimesh.load(ply, process=False)
    vertices = mesh.metadata['_ply_raw']['vertex']['data']
    def channels(names):
        return np.column_stack([vertices[n].reshape(-1) for n in names]).astype(np.float32)
    pos = channels(['x','y','z'])
    scales = np.exp(channels([f'scale_{i}' for i in range(3)]))
    quat = channels([f'rot_{i}' for i in range(4)])
    quat /= np.maximum(np.linalg.norm(quat,axis=1,keepdims=True),1e-9)
    rgb = np.clip(.5 + .28209479177387814*channels([f'f_dc_{i}' for i in range(3)]),0,1)
    alpha = 1/(1+np.exp(-np.clip(channels(['opacity']),-80,80)))
    if not all(np.isfinite(a).all() for a in [pos,scales,quat,rgb,alpha]):
        raise ValueError('Non-finite Gaussian parameter.')
    data = np.empty(len(pos),np.dtype([('p','<f4',3),('s','<f4',3),('rgba','u1',4),('q','u1',4)]))
    data['p'],data['s']=pos,scales
    data['rgba']=np.rint(np.column_stack([rgb,alpha])*255)
    data['q']=np.clip(np.rint(quat*128+128),0,255)
    out.parent.mkdir(parents=True,exist_ok=True)
    if harmonics is not None:
        coeffs = channels([f'f_rest_{i}' for i in range(9)]).reshape(len(pos),3,3)
        packed = np.zeros((len(pos),4,4),dtype='<f2')
        packed[:,0,:3] = .5 + .28209479177387814*channels([f'f_dc_{i}' for i in range(3)])
        packed[:,1:,:3] = coeffs.transpose(0,2,1)
        if not np.isfinite(packed).all():
            raise ValueError('Nonfinite spherical harmonics')
        packed.tofile(harmonics)
    data.tofile(out)
    print(f'{len(data)} gaussians, {out.stat().st_size} bytes')


def evaluate(dest, step, web=False):
    refs=json.loads((dest/'split.json').read_text())['held_out']
    native_dir=dest/'exports'/f'eval_{step}'
    read_dir=dest/'web-heldout' if web else native_dir
    rows=[]
    for ref in refs:
        im = np.asarray(Image.open(dest/'data'/ref).convert('RGBA')).astype(np.float32)/255
        alpha=im[:,:,3]
        rgb=im[:,:,:3]*alpha[:,:,None]
        pred=np.asarray(Image.open(read_dir/Path(ref).name).convert('RGB')).astype(np.float32)/255
        if pred.shape!=rgb.shape:
            raise ValueError(f'Size mismatch {ref}')
        mask=alpha>.95
        err=(rgb-pred)**2
        psnr=lambda x:float(-10*np.log10(max(1e-12,x.mean())))
        ssim, smap=structural_similarity(rgb,pred,channel_axis=2,data_range=1,full=True)
        interior=cv2.erode(mask.astype('uint8'),np.ones((7,7),'uint8'))>0
        rows.append(dict(image=ref,psnr=psnr(err),foreground_psnr=psnr(err[mask]),ssim=float(ssim),
                         foreground_ssim=float(smap[interior].mean())))
        if web:
            native=np.asarray(Image.open(native_dir/Path(ref).name).convert('RGB')).astype(np.float32)/255
            rows[-1]['native_replay_psnr']=psnr((native-pred)**2)
    avg={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='image'}
    report=dict(step=step,frames=rows,mean=avg,configuration='sRGB [0,1], antialiased black matte. Foreground alpha >.95; 7x7 SSIM interior.')
    (dest/(f'quality-{step}'+('-browser' if web else '')+'.json')).write_text(json.dumps(report,indent=2))
    print(avg)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    subs=p.add_subparsers(dest='cmd',required=True)
    s=subs.add_parser('prepare')
    s.add_argument('cameras',type=Path);s.add_argument('hull',type=Path);s.add_argument('dest',type=Path)
    s.add_argument('--resolution',type=int,default=512);s.add_argument('--hull-views-only',action='store_true',help='Train on the exact image subset that produced the initial hull.')
    s=subs.add_parser('train')
    s.add_argument('dest',type=Path);s.add_argument('brush',type=Path);s.add_argument('--steps',type=int,default=2500);s.add_argument('--max-splats',type=int,default=75000);s.add_argument('--prefix',default='capture')
    s=subs.add_parser('export');s.add_argument('ply',type=Path);s.add_argument('out',type=Path)
    s=subs.add_parser('evaluate');s.add_argument('dest',type=Path);s.add_argument('step',type=int);s.add_argument('--web',action='store_true')
    args=vars(p.parse_args());command=args.pop('cmd');globals()[command](**args)
