"""Prepare ARKit camera poses, resized sRGB photographs and foreground masks."""
import argparse, hashlib, json, platform, subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

def prepare(raw, dest, width, supplied_masks=None):
    dest.mkdir(parents=True,exist_ok=True)
    for folder in ['images','masks','matting']:
        (dest/folder).mkdir(exist_ok=True)
    tool = dest/'vision-cutout'
    swift=Path(__file__).with_name('vision_mask.swift')
    if supplied_masks is None and platform.system() != 'Darwin':
        raise ValueError('Supply registered foreground PNGs with --masks, or import a prepared cameras.json.')
    if supplied_masks is None and (not tool.exists() or tool.stat().st_mtime<swift.stat().st_mtime):
        subprocess.run(['swiftc',str(swift),'-o',str(tool)],check=True)
    records, skipped=[],[]
    for path in sorted(raw.glob('frame_*.jpg')):
        metadata=path.with_suffix('.json')
        if not metadata.exists():continue
        image=dest/'images'/path.name
        mask=dest/'masks'/(path.stem+'.png')
        with Image.open(path) as original:
            w,h=original.size
            if original.getexif().get(274,1)!=1:raise ValueError('Unsupported EXIF rotation')
            sw,sh=width,round(h*width/w)
            if not image.exists():
                original.convert('RGB').resize((sw,sh), Image.Resampling.LANCZOS).save(image,quality=94)
        if not mask.exists():
            if supplied_masks is None:
                matte=dest/'matting'/(path.stem+'.png')
                result=subprocess.run([str(tool),str(image),str(matte)],capture_output=True)
                if result.returncode:skipped.append(path.name);continue
                with Image.open(matte) as segmented:
                    alpha=np.asarray(segmented.getchannel('A'))
            else:
                with Image.open(supplied_masks/(path.stem+'.png')) as supplied:
                    if supplied.size not in ((w,h),(sw,sh)):
                        raise ValueError(f'Mask and photo dimensions differ: {path.name}')
                    alpha=np.asarray(supplied.convert('L').resize((sw,sh),Image.Resampling.NEAREST))
            n,labels,stats,centroids=cv2.connectedComponentsWithStats((alpha>127).astype('uint8'))
            if n<=1:skipped.append(path.name);continue
            main=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
            cv2.imwrite(str(mask),((labels==main)*255).astype('uint8'))
        data=json.loads(metadata.read_text())
        pose=np.array(data['cameraPoseARFrame']).reshape(4,4) @ np.diag([1,-1,-1,1])
        K=np.diag([sw/w,sh/h,1]) @ np.array(data['intrinsics']).reshape(3,3)
        records.append(dict(image='images/'+image.name,mask='masks/'+mask.name,K=K.tolist(),c2w=pose.tolist(),
                            source=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (dest/'cameras.json').write_text(json.dumps(records,indent=1))
    (dest/'excluded.json').write_text(json.dumps(skipped))
    print(len(records),'cameras with masks.',len(skipped),'failed masks',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path);p.add_argument('dest',type=Path)
    p.add_argument('--masks',type=Path);p.add_argument('--width',default=960,type=int);a=p.parse_args();prepare(a.raw,a.dest,a.width,a.masks)
