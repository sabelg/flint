"""Bake the Works' stamped steel paving, marine concrete and flowing water materials."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent
rng = np.random.default_rng(214)


def noise(height, width, cells_y, cells_x):
    grid = rng.integers(0, 256, (cells_y, cells_x), np.uint8)
    return np.asarray(Image.fromarray(grid).resize((width, height), Image.Resampling.BICUBIC), np.float32) / 255


def save(name, data):
    Image.fromarray(np.uint8(np.clip(data, 0, 255))).save(ROOT / name, quality=88, optimize=True)


n = 512
y, x = np.mgrid[:n, :n].astype(np.float32)
broad = noise(n, n, 14, 14)
fine = noise(n, n, 110, 110)
pores = rng.normal(0, 4, (n, n))
rock = 125 + 25*(broad-.5) + 31*(fine-.5) + pores
seam = np.minimum(np.minimum(x, n-1-x), np.minimum(y, n-1-y))
rock -= 35*np.exp(-seam/2.3)
for ox in [38, n-38]:
    for oy in [38,n-38]:
        rr = np.hypot(x-ox, y-oy)
        rock -= 23*np.exp(-((rr-5)/1.8)**2) + 13*np.exp(-(rr/4)**2)
aggregate = np.clip((fine-.71)*22,0,4.5)
save('hydro-concrete.jpg', np.stack((rock*1.08+aggregate,rock*1.05,rock),axis=-1))

# Use metre-space coordinates for the full room so puddles cross the panel seams.
# The same registered images encode the wet boundaries for color, roughness
# and normals. Fine aggregate comes from the court's credited stone photograph.
def floor_sheet(filename, bridge):
    size=1024
    y,x=np.mgrid[:size,:size].astype(np.float32)
    X=(x/size-.5)*(9 if bridge else 19)
    Z=(y/size-.5)*20
    grit = Image.open(ROOT/'court-cobbles.jpg').convert('L').resize((size,size))
    grain=np.asarray(grit,dtype=np.float32)-np.asarray(grit.filter(ImageFilter.GaussianBlur(3)),dtype=np.float32)
    weather=noise(size,size,27,20)
    low=noise(size,size,7,8)
    haze=noise(size,size,53,68)
    patch=(.52*low+.26*weather+.16*haze+.06*noise(size,size,98,133))
    threshold=.53 if bridge else .46
    wet=np.clip((patch-threshold)*11,0,1)
    width=1.45 if bridge else 1.50
    depth=1.94 if bridge else 1.60
    gx=X/width; gz=Z/depth
    sx=np.abs(gx-np.round(gx))*width; sz=np.abs(gz-np.round(gz))*depth
    seam=np.minimum(sx,sz)
    seed=(np.floor(gx)*47+np.floor(gz)*71)%11
    stone=122+seed*.96+grain*.42+16*(weather-.5)+26*(low-.5)+8*(haze-.5)
    stone-=36*np.exp(-seam/.018)
    stone+=8*np.exp(-((seam-.025)/.012)**2)
    screw=(np.exp(-((np.hypot(sx-.081,sz-.085)-.019)/.008)**2))
    if not bridge: stone-=42*screw
    dry=np.stack((stone*1.06,stone*1.035,stone*.99),axis=-1)
    # Window strips reflected in standing water bend with broad surface ripples.
    skew=X*.77+Z*.38+.12*np.sin(X*2+Z*.5)+.024*np.sin(5*Z)
    strip=np.maximum(0,np.cos(skew*2.8))**3
    interrupted=.45+.55*np.maximum(0,np.sin(X*.33-Z*.79+2))**1.3
    sky=strip*interrupted
    reflection=np.stack((52+sky*123,60+sky*119,60+sky*102),axis=-1)
    color=dry*(1-wet[:,:,None]*.67)+reflection*wet[:,:,None]*.67
    # A fine layer of mineral residue outlines dried puddles.
    color+=np.exp(-((patch-threshold+.014)/.023)**2)[:,:,None]*[5.5,5,3]
    if not bridge:
        # Slotted drain runs with individual worn edges and a damp well.
        channel=(np.abs(np.abs(X)-3.40)<.14) | ((np.abs(Z-3.65)<.12)&(np.abs(X)<3.43))
        phase=np.where(np.abs(np.abs(X)-3.40)<.14,Z,X)
        grate=.5+.5*np.cos(phase*47.3)
        rgb=np.stack((37+grate*68,42+grate*61,41+grate*48),axis=-1)
        color=np.where(channel[:,:,None],rgb,color)
        sill=np.minimum(np.abs(np.abs(np.abs(X)-3.40)-.15),np.where(np.abs(X)<3.45,np.abs(np.abs(Z-3.65)-.13),40))
        color+=np.exp(-sill/.014)[:,:,None]*[24,21,11]
    else: channel=np.zeros_like(wet,dtype=bool)
    rough=(.76-.49*wet-.09*channel)*255
    metallic=(.18+.38*wet+.37*channel)*255
    save(filename+'.jpg',color)
    save(filename+'-orm.jpg',np.stack((250-seed*2-38*np.exp(-seam/.019),rough,metallic),axis=-1))
    h=.40*grain+.19*stone-26*np.exp(-seam/.015)-16*screw*(not bridge)
    dy,dx=np.gradient(h); nx=-.036*dx*(1-wet*.86); ny=-.036*dy*(1-wet*.86)
    unit=np.sqrt(1+nx*nx+ny*ny)
    save(filename+'-normal.jpg',127.5+127.5*np.stack((nx/unit,ny/unit,1/unit),axis=-1))
floor_sheet('hydro-deck',False)
floor_sheet('hydro-bridge',True)

# Smoothly wrapped turbulence makes the moving cascade tile in both axes.
def periodic(rows,cols):
    field=rng.random((rows,cols))
    yy,xx=np.mgrid[:n,:n].astype(np.float32)
    yy*=rows/n; xx*=cols/n
    iy,ix=yy.astype(int),xx.astype(int)
    fy,fx=yy-iy,xx-ix
    fy=fy*fy*(3-2*fy);fx=fx*fx*(3-2*fx)
    return (1-fy)*((1-fx)*field[iy,ix]+fx*field[iy,(ix+1)%cols])+fy*((1-fx)*field[(iy+1)%rows,ix]+fx*field[(iy+1)%rows,(ix+1)%cols])
u,v = x/n,y/n
warp=.011*np.sin(2*np.pi*(u*3+v))+.012*(periodic(4,12)-.5)
def streaming(rows,cols):
    field=periodic(rows,cols); shift=np.round(warp*n).astype(int)
    return np.take_along_axis(field,(x.astype(int)+shift)%n,axis=1)
ropes=streaming(4,27); braided=streaming(15,138); mist=periodic(64,86)
foam=np.clip((ropes*.52+braided*.39+mist*.22-.20)*1.50,0,1)
save('hydro-cascade.jpg',np.array([83,103,103])+foam[:,:,None]*[177,158,149])
height=ropes*.62+braided*.26
dy,dx=np.gradient(height)
normal=np.stack((-dx*3,-dy*5,np.ones_like(dx)),axis=-1)
save('hydro-water-normal.jpg',127.5+127.5*normal/np.linalg.norm(normal,axis=-1,keepdims=True))
# Wind shears the reflections of bright mullions across the lower race.
swell=periodic(13,9); fleck=periodic(54,28)
thread=v+.08*(swell-.5)+.05*np.sin(2*np.pi*(2*u+v))
image=(np.sin(2*np.pi*(9*thread+u)*1.)*.5+.5)**6
refl=periodic(3,11)*image+np.clip(fleck-.75,0,1)*.45
save('hydro-pool.jpg',np.array([28,55,58])+refl[:,:,None]*[101,117,111]+swell[:,:,None]*[13,24,18])
# Hot-dip and condensate leave a patchy, vertical patina on tall cylinders.
rr=periodic(4,38); scales=periodic(53,68); fan=periodic(14,8)
tone=149+rr*28+(fan-.5)*39+(scales-.5)*20
oxide=np.clip((fan+rr*.31-.82)*3,0,1)
drips=np.clip((streaming(5,71)-.64)*3,0,1)*oxide
save('hydro-cladding.jpg',np.stack((tone+oxide*12,tone+2-oxide*8,tone-3-oxide*23),axis=-1)-drips[:,:,None]*17)


# Cobalt enamel registration plates, rebuilt with the system DejaVu type.
def make_plates():
    plate = Image.new('RGB',(512,512))
    draw = ImageDraw.Draw(plate)
    font = '/usr/share/fonts/truetype/dejavu/DejaVuSans'
    labels = [('NORTH WORKS','CLARIFIER 01','FLOW  36 L/s'),('NORTH WORKS','CLARIFIER 02','FLOW  24 L/s'),
              ('CIVIC WATER','GATE 03','LOWER CHANNEL'),('CIVIC WATER','PENSTOCK 04','INTAKE ACCESS')]
    for row,(top,name,small) in enumerate(labels):
        y = row*128
        draw.rectangle((0,y,511,y+127), fill=(50,77,77))
        draw.rounded_rectangle((7,y+5,504,y+122),radius=8,outline=(177,165,128),width=3)
        for x in [19,492]:
            for dy in [17,111]:
                draw.ellipse((x-4,y+dy-4,x+4,y+dy+4),fill=(151,156,143))
                draw.line((x-2,y+dy+2,x+2,y+dy-2),fill=(65,68,63),width=2)
        for txt,dy,sz in ((top,11,17),(name,31,43),(small,89,16)):
            face=ImageFont.truetype(font+('-Bold.ttf' if dy==31 else '.ttf'),sz)
            draw.text((256,y+dy),txt,fill=(224,216,178),font=face,anchor='mt')
    plate.save(ROOT/'hydro-plates.jpg',quality=91)
make_plates()
