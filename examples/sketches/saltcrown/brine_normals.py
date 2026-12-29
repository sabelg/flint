"""Bake a periodic normal tile from wind waves, broad swells and capillary ripples."""
from pathlib import Path
import numpy as np
from PIL import Image

size = 512
v, u = np.mgrid[0:size, 0:size] * (2*np.pi/size)
rng = np.random.default_rng(1702)
height = np.zeros_like(v)
for i in range(27):
    kz = rng.integers(4, 55)
    kx = rng.integers(-kz//3, kz//2)
    phase = rng.uniform(0,2*np.pi)
    bend = .7*np.sin(v*2-u*3+phase) + .4*np.cos(u*7+v+phase*.51)
    height += .75/kz**1.13 * np.cos(kz*v+kx*u+bend+phase)
slope_x = (np.roll(height,-1,1)-np.roll(height,1,1))*size/(4*np.pi)
slope_y = (np.roll(height,-1,0)-np.roll(height,1,0))*size/(4*np.pi)
normals = np.stack([-.12*slope_x,-.12*slope_y,np.ones_like(v)], axis=-1)
normals /= np.linalg.norm(normals,axis=-1,keepdims=True)
rgb = np.rint((normals+1)*127.5).astype(np.uint8)
Image.fromarray(rgb).save(Path(__file__).with_name('brine-ripples.jpg'),quality=93,subsampling=0)

# Ship materials share a tile sheet. Keep the top-right tile on a continuous
# sail UV layout so its reinforcing tapes and repair stitches cross panel seams.
from PIL import ImageDraw, ImageFilter
n=512
y,x=np.mgrid[0:n,0:n]/n
def field(w,h):
    grid=rng.integers(0,255,(h,w),dtype=np.uint8)
    return np.asarray(Image.fromarray(grid).resize((n,n),Image.Resampling.BICUBIC))/255

def swatch(base, detail):
    return Image.fromarray(np.uint8(np.clip(np.array(base)[None,None,:]+detail[:,:,None],0,255)))

dye=8*(field(9,12)-.5)+4*(field(32,32)-.5)+rng.normal(0,.85,(n,n))
weave=1.6*np.sin(x*2*np.pi*191)+2.0*np.sin(y*2*np.pi*160+x*3)
canvas=swatch([239,236,226],dye+weave-8*y**4)
d=ImageDraw.Draw(canvas)
for j in range(1,10):
    px=int(j*n/10)
    d.line((px-1,0,px-1,n),fill=(195,186,171),width=1)
    d.line((px+1,0,px+1,n),fill=(250,240,225),width=1)
for x0,y0,w,h in [(120,246,43,34),(352,344,47,39),(280,77,29,16)]:
    d.rectangle((x0,y0,x0+w,y0+h),fill=(225,219,200),outline=(196,185,167))
    for i in range(x0+2,x0+w-2,5):
        d.line((i,y0+1,i+2,y0+1),fill=(248,243,224))
grain=8*(field(4,48)-.5)+11*(field(10,100)-.5)+5*np.sin(y*230+field(4,12)*10)+rng.normal(0,1.75,(n,n))
timber=swatch([231,225,216],grain)
d=ImageDraw.Draw(timber)
for i in range(84):
    xx=int(rng.integers(0,n));yy=int(rng.integers(0,n))
    d.line((xx,yy,xx+int(rng.integers(3,32)),yy),fill=(205,195,183),width=1)
atlas=Image.new('RGB',(n*2,n*2))
atlas.paste(timber,(0,0));atlas.paste(canvas,(n,0))
atlas.paste(canvas,(0,n));atlas.paste(timber,(n,n))
atlas.save(Path(__file__).with_name('chandlery.jpg'),quality=91,subsampling=0)
