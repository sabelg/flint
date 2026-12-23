"""Compare exactly the same withheld camera views and sampled scanner surface."""
import ctypes,json,subprocess,sys,time
from pathlib import Path
import cv2
import numpy as np
import trimesh
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
from skimage.metrics import structural_similarity
from surface import View
root=Path.cwd()
work=root/'experiments/capture-honda'
metrics=work/'validation'
metrics.mkdir(exist_ok=True)
binary=metrics/'raster.dylib'
src=Path(__file__).with_name('raster.c')
subprocess.run(['cc','-O3','-shared','-fPIC',str(src),'-o',str(binary)],check=True)
draw=ctypes.CDLL(str(binary)).raster
I=ctypes.c_int;P=ctypes.c_void_p
draw.argtypes=[I,I,I,P,P,I,I,P,P,P,P];draw.restype=None
records=json.loads((work/'cameras.json').read_text())
views=[View(work,r) for r in records[4::10]]
reference=root/'public/visuals/realcar/scan.glb'

def samples(mesh):
    return trimesh.sample.sample_surface(mesh,150000,seed=42)[0]
def distribution(d):
    return {'median_cm':float(np.median(d)*100),'p90_cm':float(np.quantile(d,.9)*100),'within_5cm':float(np.mean(d<=.05))}
def load(path):
    return trimesh.load(path,force='mesh',process=False)
ref=samples(load(reference))
def evaluate(path,key):
    mesh=load(path)
    mat=mesh.visual.material
    img=mat.baseColorTexture if hasattr(mat,'baseColorTexture') else mat.image
    atlas=np.ascontiguousarray(np.asarray(img.convert('RGB')))
    uv=np.ascontiguousarray(mesh.visual.uv[mesh.faces],dtype='float32')
    rendered=[];rows=[];heldout=[]
    for i,v in enumerate(views):
        pos,z=v.project(mesh.vertices)
        w,h=480,round(480*v.h/v.w)
        tri=np.ascontiguousarray(np.column_stack([pos*w/v.w,z])[mesh.faces],dtype='float32')
        rgb=np.full((h,w,3),245,'uint8');mask=np.zeros((h,w),'uint8');depth=np.empty((h,w),'float32')
        draw(w,h,len(tri),tri.ctypes.data,uv.ctypes.data,atlas.shape[1],atlas.shape[0],atlas.ctypes.data,rgb.ctypes.data,mask.ctypes.data,depth.ctypes.data)
        gt=cv2.resize(np.array(Image.open(v.path).convert('RGB')),(w,h),interpolation=cv2.INTER_AREA)
        fg=cv2.resize(v.mask,(w,h),interpolation=cv2.INTER_NEAREST)>127
        gt[~fg]=245
        mse=np.mean((gt[fg].astype(float)-rgb[fg].astype(float))**2)
        _,ssim=structural_similarity(gt,rgb,channel_axis=2,data_range=255,full=True)
        heldout.append({'image':v.name,'psnr_db':float(10*np.log10(255**2/mse)),'ssim':float(ssim[fg].mean()),'iou':float(((mask>0)&fg).sum()/((mask>0)|fg).sum())})
        if i in [0,3,7,11]:
            rows.append(np.concatenate([gt,rgb],axis=1))
    Image.fromarray(np.concatenate(rows)).resize((720,1080)).save(metrics/(key+'.jpg'),quality=90)
    obj=samples(mesh)
    results={'views':heldout,'mean':{k:float(np.mean([r[k] for r in heldout])) for k in ('psnr_db','ssim','iou')},
             'sampled_own_to_ref':distribution(cKDTree(ref).query(obj)[0]),'sampled_ref_to_own':distribution(cKDTree(obj).query(ref)[0])}
    (metrics/(key+'.json')).write_text(json.dumps(results,indent=2))
    print(key,results['mean'],results['sampled_ref_to_own'],flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or ['scan','6','12','24','48','96','134']:
        p=reference if key=='scan' else work/'recon'/key/'photo.glb'
        evaluate(p,key)
