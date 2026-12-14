"""Reconstruct in an SfM-only gauge, then align training cameras for held-out evaluation."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from surface import View, carve, estimate_center, texture
from controls_sfm import BASE, OUT, write_json


def read_model(path):
    cameras = {}
    for line in (path / 'cameras.txt').read_text().splitlines():
        if line.startswith('#'):
            continue
        cid, model, w, h, f, cx, cy, radial = line.split()
        if model != 'SIMPLE_RADIAL':
            raise ValueError(f'Unsupported blind camera {model}')
        # COLMAP centers the top-left pixel at (0.5, 0.5); OpenCV uses (0, 0).
        K = np.array([[float(f), 0., float(cx)-.5], [0., float(f), float(cy)-.5], [0., 0., 1.]])
        cameras[cid] = (K, np.array([float(radial), 0., 0., 0.]), (int(w), int(h)))
    lines = [s for s in (path / 'images.txt').read_text().splitlines() if not s.startswith('#')]
    poses = {}
    for line in lines[::2]:
        _, *params, cid, name = line.split()
        rotation = Rotation.from_quat(list(map(float,params[:4])), scalar_first=True).as_matrix()
        pose = np.eye(4)
        pose[:3,:3] = rotation.T
        pose[:3,3] = -rotation.T @ np.array(params[4:7],float)
        poses[name] = (pose, cameras[cid])
    return poses


def fit_centers(estimated, reference):
    a, b = np.asarray(estimated), np.asarray(reference)
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, singular, vt = np.linalg.svd(ac.T @ bc)
    signs = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rotation = (u @ np.diag(signs) @ vt).T
    scale = (singular * signs).sum() / np.square(ac).sum()
    transform = np.eye(4)
    transform[:3,:3] = scale * rotation
    transform[:3,3] = b.mean(0) - scale * rotation @ a.mean(0)
    return transform


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('model', type=Path, help='COLMAP text model from blind training frames only')
    args = cli.parse_args()
    source = BASE / 'experiments/capture-honda'
    out = OUT / 'honda-blind-mesh'
    for subdir in ('images','masks'):
        (out / subdir).mkdir(exist_ok=True, parents=True)
    clock = time.perf_counter()
    estimated = read_model(args.model)
    subset = json.loads((source / 'recon/48/metrics.json').read_text())['training']
    names = [Path(p).name for p in subset]
    if not set(names) <= estimated.keys():
        raise ValueError('The full matched 48-view evaluation requires all selected poses in one component')
    training = []
    for name in names:
        pose, (K, distortion, size) = estimated[name]
        # Remove only the distortion estimated from the unknown-pose RGB observations.
        mx,my = cv2.initUndistortRectifyMap(K,distortion,np.eye(3),K,size,cv2.CV_32FC1)
        image = cv2.imread(str(source / 'images' / name))
        mask_name = Path(name).with_suffix('.png')
        mask = cv2.imread(str(source / 'masks' / mask_name),cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(out / 'images' / mask_name),cv2.remap(image,mx,my,cv2.INTER_LINEAR))
        cv2.imwrite(str(out / 'masks' / mask_name),cv2.remap(mask,mx,my,cv2.INTER_NEAREST))
        record = {'image':f'images/{mask_name}', 'mask':f'masks/{mask_name}', 'K':K.tolist(), 'c2w':pose.tolist()}
        training.append(View(out,record))
    center = estimate_center(training)
    # Use relative camera distance for grid spacing. Absolute scale is unobservable in monocular SfM.
    radius = np.median([np.linalg.norm(v.center-center) for v in training])
    coarse = carve(training,center-radius*.85,center+radius*.85,radius*.030)
    low, high = coarse.bounds
    mesh = carve(training,low-radius*.045,high+radius*.045,radius*.008)
    standalone = out / 'sfm-unscaled.glb'
    texture(mesh, training[:24], standalone)
    mesh.export(out / 'sfm-unscaled.ply')
    reconstruction_seconds = time.perf_counter() - clock

    # Scanner information is first used here, after the SfM-gauge output exists.
    records = json.loads((source/'cameras.json').read_text())
    train_ref = {Path(r['image']).name:np.array(r['c2w']) for i,r in enumerate(records) if i % 10 != 4}
    assert set(estimated) <= train_ref.keys()
    transform = fit_centers([v[0][:3,3] for v in estimated.values()], [train_ref[k][:3,3] for k in estimated])
    aligned = trimesh.load(standalone, force='mesh', process=False)
    aligned.apply_transform(transform)
    dest = out/'aligned.glb'
    dest.write_bytes(aligned.export(file_type='glb'))
    write_json(out/'result.json',{'pose_only_views':sorted(estimated),'geometry_training':names,
               'texture_training':names[:24], 'held_out':[r['image'] for r in records[4::10]],
               'triangles':len(mesh.faces),'blind_gauge_voxel_size':radius*.008,
               'evaluation_similarity':transform.tolist(), 'seconds_geometry_and_texture':reconstruction_seconds,
               'bytes':dest.stat().st_size, 'camera_model':str(args.model),
               'source_poses_used_for':'established subset IDs shared between controls; evaluation-only gauge alignment of 134 training centers after writing sfm-unscaled.glb; held-out views only evaluated'})
    from validate import evaluate
    evaluate(dest,'blind-48')


if __name__=='__main__':
    main()
