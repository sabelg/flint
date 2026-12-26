"""Optional offline calibration of trusted local photo sets for the Flint tour.

Use with the upstream MapAnything Apache and DA3 Small Python environments.
The two inference commands can use different environments. Only scalar fits
are used by the Mojo build. No weights or third-party pixels enter the tour.
"""
from pathlib import Path
import argparse, json
import numpy as np

SOURCES=(("g87","events16","g65"),("ag1","ag0","g81"))

def infer(root, mode, device):
    import torch
    if mode=="map":
        from mapanything.models import MapAnything
        from mapanything.utils.image import load_images
        model=MapAnything.from_pretrained(str(root/"map-anything-apache")).to(device).eval()
    else:
        from depth_anything_3.api import DepthAnything3
        model=DepthAnything3.from_pretrained(str(root/"DA3-SMALL")).to(device).eval()
    with torch.inference_mode():
        for group in SOURCES:
            photos=[str(root/"photos"/(name+".png")) for name in group]
            if mode=="map":
                pred=model.infer(load_images(photos),use_amp=device=="cuda",amp_dtype="bf16",apply_mask=True,mask_edges=True)
                for name,p in zip(group,pred):
                    np.savez_compressed(root/(name+"-map.npz"),**{
                        k:p[k][0].cpu().float().numpy() for k in
                        ("pts3d","camera_poses","intrinsics","depth_z","mask","img_no_norm")})
            else:
                pred=model.inference(image=photos,process_res=504)
                for i,name in enumerate(group):
                    np.savez_compressed(root/(name+"-da.npz"),depth=pred.depth[i],
                        K=pred.intrinsics[i],pose=pred.extrinsics[i],rgb=pred.processed_images[i])

def fit(root,name):
    from scipy.ndimage import map_coordinates
    a=np.load(root/(name+"-map.npz"))
    b=np.load(root/(name+"-da.npz"))
    z=a["depth_z"].squeeze()
    height,width=z.shape
    h,w=b['depth'].shape
    # Align the two centered crops by the shorter relative dimension.
    scale=min(w/width,h/height)
    v,u=np.indices(z.shape)
    grid=[(v+.5-height/2)*scale+h/2-.5,(u+.5-width/2)*scale+w/2-.5]
    depth=map_coordinates(b['depth'],grid,order=1)
    other=np.stack([map_coordinates(b["rgb"][:,:,i],grid,order=1) for i in range(3)],axis=-1)
    match=np.mean(abs(other/255.-a["img_no_norm"]),axis=-1)<.08
    good=match&(a['mask'].squeeze()>0)&(z>.01)&(depth>.001)&np.isfinite(z+depth)
    if good.sum()<1000:raise ValueError("Insufficient valid correspondence for "+name)
    ratio=np.median(z[good]/depth[good])
    relative=np.abs(z[good]-depth[good]*ratio)/z[good]
    focal=np.array([a['intrinsics'][0,0],b['K'][0,0]/scale])
    gap=focal.max()/focal.min()-1
    accepted=gap<.10 and np.median(relative)<.18 and good.mean()>.4
    return dict(image=name,accepted=bool(accepted),overlap=float(good.mean()),focal_gap=float(gap),
        median_relative_residual=float(np.median(relative)),fov_y_rad=float(2*np.arctan(height/2/focal.mean())))
def export(root,out):
    rows=[fit(root,n) for group in SOURCES for n in group]
    print(json.dumps(rows,indent=2))
    (root/'fit.json').write_text(json.dumps(rows,indent=2))
    fits={q['image']:q['fov_y_rad'] for q in rows if q['accepted']}
    if not {'g65','events16'}<=fits.keys():raise ValueError('Keep existing view calibration until captures agree')
    out.write_text('"""Vertical view angles from dual depth calibration, in radians."""\n'
        +''.join(f"comptime {n}=Float32({fits[source]:.6f})\n" for n,source in
          [('BAR_FOV','g65'),('JERSEY_FOV','events16')]))

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=['map','da','fit'])
    cli.add_argument('capture_dir',type=Path)
    cli.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    args=cli.parse_args()
    if args.mode=='fit':export(args.capture_dir,Path(__file__).with_name('capture_fit.mojo'))
    else:infer(args.capture_dir,args.mode,args.device)
