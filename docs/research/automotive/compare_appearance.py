"""Compare four exterior renderings in the same withheld calibrated cameras."""
import ctypes
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

HERE=Path(__file__).resolve().parent
import validate_surface
from validate_surface import draw, load_asset

ROOT=Path.cwd()
EXP=ROOT/'experiments/gaussian-honda'
OUT=ROOT/'experiments/capture-honda/validation'
ASSETS=ROOT/'public/visuals/realcar'
FRAMES=json.loads((EXP/'data/transforms_test.json').read_text())['frames']
library=OUT/'appearance-raster.dylib'
subprocess.run(['cc','-O3','-shared','-fPIC',str(Path(validate_surface.__file__).with_name('raster.c')),'-o',str(library)],check=True)
raster=ctypes.CDLL(str(library)).raster
assets={k:load_asset(ASSETS/(k+'.glb')) for k in ['scan','photo','blind']}
report={k:[] for k in [*assets,'gaussian']}
sheet=Image.new('RGB',(5*256,3*192+40),'#f7f7f5')
draw_text=ImageDraw.Draw(sheet)
for i,name in enumerate(['Fotografia reservada','Escaner','Malla calibrada','Camaras estimadas','Gaussianas']):
    draw_text.text((i*256+8,14),name,fill='#171717')
for index,frame in enumerate(FRAMES):
    path=frame['file_path']
    ref=np.asarray(Image.open(EXP/'data'/path).convert('RGBA')).astype('float32')/255
    alpha=ref[:,:,3];target=ref[:,:,:3]*alpha[:,:,None]
    mask=alpha>.95
    interior=cv2.erode(mask.astype('uint8'),np.ones((7,7),'uint8'))>0
    pose=np.asarray(frame['transform_matrix'])@np.diag([1,-1,-1,1])
    K=np.array([[frame['fl_x'],0,frame['cx']],[0,frame['fl_y'],frame['cy']],[0,0,1.]])
    images=[target]
    for key in report:
        if key=='gaussian':
            rgb=np.asarray(Image.open(EXP/'web-heldout'/Path(path).name).convert('RGB'))
        else:
            rgb,valid=draw(*assets[key],frame['w'],frame['h'],K,pose,raster)
            rgb[~valid]=0
        pred=rgb.astype('float32')/255
        images.append(pred)
        _,ss=structural_similarity(target,pred,channel_axis=2,data_range=1,full=True)
        report[key].append(dict(image=path,foreground_psnr=float(-10*np.log10(((target-pred)**2)[mask].mean())),
                                foreground_ssim=float(ss[interior].mean())))
    if index in (0,6,12):
        for col,img in enumerate(images):
            sheet.paste(Image.fromarray((255*img).round().astype('uint8')).resize((256,192),Image.Resampling.LANCZOS),(col*256,40+192*(index//6)))
sheet.save(OUT/'comparacion-comun.jpg',quality=93)
summary={k:{metric:float(np.mean([f[metric] for f in rows])) for metric in ['foreground_psnr','foreground_ssim']} for k,rows in report.items()}
(OUT/'appearance-comparison.json').write_text(json.dumps(dict(mean=summary,frames=report,protocol='15 held out, 512x384, cine cameras in ARKit space, full opacity > .95 for foreground PSNR and 7x7 erosion for SSIM, black matte, sRGB. Mesh CPU z-buffer with bilinear atlas. Gaussians WebGL2 on M4.'),indent=2))
print(summary)
