"""Estimate orbit cameras from an ordered RGB directory with native COLMAP.

The global map sees training views only. The frozen map registers held-out images
in a separate database. Distances have relative units unless a baseline is measured.
"""
import json
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation


def estimate(paths, work, width):
    import pycolmap

    work.mkdir(parents=True,exist_ok=True)
    done=work/'estimated/cameras-ready.json'
    if done.exists():
        return work/'estimated'
    training=work/'training';all_images=work/'all'
    training.mkdir(exist_ok=True);all_images.mkdir(exist_ok=True)
    held=set(range(4,len(paths),10))
    mapping={}
    for i,path in enumerate(paths):
        name=f'frame_{i:05d}.jpg'
        mapping[name]=path.name
        full=all_images/name
        if not full.exists():
            with Image.open(path) as im:
                im=ImageOps.exif_transpose(im).convert('RGB')
                im.thumbnail((width,width),Image.Resampling.LANCZOS)
                im.save(full,quality=96)
        if i not in held and not (training/name).exists():
            (training/name).hardlink_to(full)
    def cmd(*args):
        with (work/'colmap.log').open('a') as log:
            command=['colmap',*map(str,args)];print(' '.join(command),file=log,flush=True)
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
    train_db=work/'training.db'
    def features(db,folder):
        cmd('feature_extractor','--database_path',db,'--image_path',folder,
            '--ImageReader.camera_model','SIMPLE_RADIAL','--ImageReader.single_camera','1',
            '--FeatureExtraction.use_gpu','0','--FeatureExtraction.num_threads','4',
            '--SiftExtraction.max_num_features','1400')
    def match(db):
        matcher='exhaustive_matcher' if len(paths)<=50 else 'sequential_matcher'
        opts=['--SequentialMatching.overlap','5','--SequentialMatching.quadratic_overlap','0'] if matcher=='sequential_matcher' else []
        cmd(matcher,'--database_path',db,'--FeatureMatching.use_gpu','0',
            '--FeatureMatching.num_threads','2','--SiftMatching.cpu_brute_force_matcher','1',*opts)
    sparse=work/'sparse';sparse.mkdir(exist_ok=True)
    if not list(sparse.glob('*/images.bin')):
        features(train_db,training);match(train_db)
        cmd('global_mapper','--database_path',train_db,'--image_path',training,'--output_path',sparse,
            '--GlobalMapper.num_threads','4','--GlobalMapper.random_seed','9')
    models=[(pycolmap.Reconstruction(p.parent),p.parent) for p in sparse.glob('*/images.bin')]
    if not models:raise ValueError('COLMAP no recuperó un modelo conectado. Consulte colmap.log.')
    model,folder=max(models,key=lambda pair:pair[0].num_reg_images())
    if model.num_reg_images()!=len(paths)-len(held):
        raise ValueError(f'Secuencia incompleta: {model.num_reg_images()} de {len(paths)-len(held)} vistas de entrenamiento registradas. Se conserva el modelo parcial.')
    train_ids={im.name for im in model.images.values() if im.has_pose}
    # Preserve training camera/point estimates. The validation photos can be
    # localized against this map, but must never modify any reconstruction input.
    val_dir=work/'validation-poses'
    val_dir.mkdir(exist_ok=True)
    if not (val_dir/'images.bin').exists():
        val_db=work/'validation.db'
        if val_db.exists():val_db.unlink()
        with sqlite3.connect(train_db) as a,sqlite3.connect(val_db) as b:a.backup(b)
        features(val_db,all_images);match(val_db)
        cmd('image_registrator','--database_path',val_db,'--input_path',folder,'--output_path',val_dir,
            '--Mapper.num_threads','4')
    val=pycolmap.Reconstruction(val_dir)
    registered={im.name:(m,im) for m in [val,model] for im in m.images.values() if im.has_pose}
    if set(mapping)!=set(registered):
        raise ValueError('Las vistas de validación no se pudieron localizar. Se conserva el mapa de entrenamiento.')
    poses={}
    for name,(model_,im) in registered.items():
        p=im.cam_from_world().inverse().matrix()
        poses[name]=np.vstack([p,[0,0,0,1]])
    up=np.mean([-poses[name][:3,1] for name in sorted(train_ids)],axis=0)
    if np.linalg.norm(up)<.1:raise ValueError('Orientación vertical ambigua.')
    rotate=Rotation.align_vectors([[0,1,0]],[up/np.linalg.norm(up)])[0].as_matrix()
    centers=np.stack([poses[n][:3,3] for n in sorted(train_ids)])
    center=np.median(centers,axis=0)
    radius=np.median(np.linalg.norm(centers-center,axis=1))
    if radius<1e-6:raise ValueError('Trayectoria sin paralaje.')
    out=work/'estimated';out.mkdir(exist_ok=True)
    for name,(model_,im) in registered.items():
        cam=model_.cameras[im.camera_id]
        if cam.model.name!='SIMPLE_RADIAL':raise ValueError(f'Unsupported camera {cam.model}')
        f,cx,cy,k=cam.params
        K=np.array([[f,0,cx-.5],[0,f,cy-.5],[0,0,1.]])
        img=cv2.imread(str(all_images/name))
        rectified=cv2.undistort(img,K,np.array([k,0,0,0.]),None,K)
        if not cv2.imwrite(str(out/name),rectified,[cv2.IMWRITE_JPEG_QUALITY,96]):raise OSError(name)
        pose=poses[name].copy()
        pose[:3,3]=5*rotate@(pose[:3,3]-center)/radius
        pose[:3,:3]=rotate@pose[:3,:3]
        (out/Path(name).with_suffix('.json')).write_text(json.dumps(dict(intrinsics=K.ravel().tolist(),
            cameraPoseARFrame=(pose@np.diag([1,-1,-1,1])).ravel().tolist(),source=mapping[name])))
    done.write_text(json.dumps(dict(sources=mapping,training=sorted(train_ids),held_out=sorted(set(mapping)-train_ids),
        units='relative; median training orbit radius normalized to 5',source_model=str(folder))))
    return out
