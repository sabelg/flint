"""Prepare a calibrated vehicle capture and install its manifest in a local lab.

Accepts native ARKit/3DRealCar frames, or a validated cameras.json with metric
OpenCV camera-to-world transforms, RGB paths, masks and rectified intrinsics.
"""
import argparse
import fcntl
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from prepare import prepare
from estimate import estimate
from surface import reconstruct, View, estimate_center
from coverage import coverage

HERE = Path(__file__).resolve().parent



def inputs(source):
    if source.is_file():
        records = json.loads(source.read_text())
        return [source] + [source.parent / r[k] for r in records for k in ('image', 'mask')]
    photos = sorted(source.glob('frame_*.jpg'))
    paired = [photo for photo in photos if photo.with_suffix('.json').exists()]
    if paired and len(paired) != len(photos):
        raise ValueError('Incomplete camera metadata for frame_*.jpg in ' + str(source))
    if not paired:
        return sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png'})
    return [p for photo in photos for p in (photo, photo.with_suffix('.json'))]


def validate(cameras):
    records = json.loads(cameras.read_text())
    if len(records) < 7 or len({r['image'] for r in records}) != len(records):
        raise ValueError('Se necesitan seis vistas de entrenamiento, una de validación y nombres únicos.')
    for r in records:
        k, pose = np.asarray(r['K']), np.asarray(r['c2w'])
        if (k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all()
            or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(pose[3], [0, 0, 0, 1]) or not np.isclose(np.linalg.det(pose[:3, :3]), 1, atol=.01)):
            raise ValueError('Pose o calibración inválida en '+r['image'])
        with Image.open(cameras.parent / r['image']) as rgb, Image.open(cameras.parent / r['mask']) as mask:
            if rgb.size != mask.size or mask.convert('L').getextrema() != (0, 255):
                raise ValueError('Máscara ausente, desalineada o vacía en '+r['image'])
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--id', required=True)
    p.add_argument('--credit', required=True)
    p.add_argument('--license', required=True)
    p.add_argument('--width', type=int, default=960)
    p.add_argument('--views', type=int, default=48)
    p.add_argument('--masks', type=Path, help='Aligned PNG foreground masks for input frames.')
    p.add_argument('--reference', type=Path, help='Optional textured metric scanner GLB for independent validation.')
    p.add_argument('--export-root', type=Path, help='Optional static site document root for the GLB and collection manifest.')
    a = p.parse_args()
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]{0,60}', a.id) or a.views < 6 or a.width < 64:
        p.error('Identificador, resolución o número de vistas inválidos.')
    src = a.source.resolve()
    base = src.parent if src.is_file() else src
    files=inputs(src)
    if not files: p.error('No se encontraron fotografías.')
    blind=src.is_dir() and not any(f.suffix=='.json' for f in files)
    if blind and a.reference: p.error('La comparación métrica requiere alinear primero el modelo estimado con la referencia.')
    sources = {str(f.relative_to(base)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    masks={}
    if a.masks:
        if src.is_file():p.error('Prepared cameras already identify their masks.')
        mask_paths=sorted(a.masks.glob('*.png'))
        if not mask_paths:p.error('No PNG foreground masks found.')
        masks={m.name:hashlib.sha256(m.read_bytes()).hexdigest() for m in mask_paths}
    code = [HERE/'prepare.py', HERE/'surface.py', HERE/'process.py', HERE/'estimate.py', HERE/'coverage.py', HERE/'vision_mask.swift',
            HERE/'validate_surface.py', HERE/'raster.c']
    key = dict(inputs=sources, masks=masks, width=a.width, scripts={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in code})
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    work = a.work.resolve() / digest
    work.mkdir(parents=True, exist_ok=True)
    with (work/'process.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (work/'inputs.json').write_text(json.dumps(key, indent=2))
        cameras = src if src.is_file() else work/'prepared/cameras.json'
        if not cameras.exists():
            raw=estimate(files,work/'sfm',a.width) if blind else src
            prepare(raw, cameras.parent, a.width, a.masks)
        if blind and len(json.loads(cameras.read_text()))!=len(files):
            raise ValueError('Una máscara falló. Revise excluded.json antes de utilizar las particiones.')
        records = validate(cameras)
        count = min(a.views, len(records)-len(records[4::10]))
        result = work/'recon'/str(count)
        if not all((result/name).is_file() for name in ['metrics.json','photo.glb','hull.ply']):
            (result/'metrics.json').unlink(missing_ok=True)
        reconstruct(cameras, work/'recon', [count])
        report = json.loads((result/'metrics.json').read_text())
        if a.reference:
            ref = a.reference.resolve()
            refhash = hashlib.sha256(ref.read_bytes()).hexdigest()[:12]
            out = result/('validation-'+refhash)
            if not (out/'metrics.json').is_file():
                subprocess.run([sys.executable, str(HERE/'validate_surface.py'),
                    str(cameras), str(out), str(ref), str(result/'photo.glb')], check=True)
        used=set(report['training'])
        views=[View(cameras.parent,r) for r in records if r['image'] in used]
        directions=coverage(views,estimate_center(views))
        low, high = np.asarray(report['bounds'])
        center = (low+high)/2
        scale = max(high-low)
        slug = f'{a.id}-{digest}-{count}'
        prefix='/visuals/runs/'+slug+'/'
        variant = dict(label='Reconstrucción fotográfica',glb=prefix+'photo.glb',triangles=report['triangles'],
            bytes=report['bytes'], source=a.credit, photos=count, method=report['method'],
            caption=f'{a.credit} · {count} fotografías calibradas.', limits='Exterior por siluetas. Concavidades y superficies ocultas carecen de verificación.')
        manifest = dict(id=a.id, license=a.license, default='photo', input_digest=digest,
            camera=dict(target=center.tolist(),offset=(np.array([.80,.30,.82])*scale).tolist()),
            variants=dict(photo=variant), model_sha256=hashlib.sha256((result/'photo.glb').read_bytes()).hexdigest(),
            coverage=directions,validation=dict(held_out=report['held_out'],mask_iou=report['mean_held_out_iou']),
            scale='relative' if blind else 'metric', poses='COLMAP' if blind else 'supplied',system=platform.platform())
        (result/'collection.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        if a.export_root:
            target=a.export_root.resolve()/'visuals/runs'/slug
            target.mkdir(parents=True,exist_ok=True)
            for filename in ('photo.glb','collection.json'):
                tmp=target/(filename+'.tmp')
                shutil.copyfile(result/filename,tmp)
                tmp.replace(target/filename)
            print('Exported manifest: '+prefix+'collection.json')
        print(result)


if __name__ == '__main__':
    main()
