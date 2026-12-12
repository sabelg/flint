"""Bake photographic slate, patterned daylight, enamel wear, and rolled panes.

The source archive includes the finished bakes. To rebuild, run this module
with NumPy, Pillow and curl. --cache selects the directory for the CC0 scans.
"""

import argparse
import hashlib
import subprocess
import struct
from math import cos, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).resolve().parent
SCANS = {
    "pavement_01": {
        "diff": "873548d5e922973bd0cbe799f8e25853",
        "nor_gl": "cfcd1136976394bc8e81d448574c4879",
        "arm": "2ca641db9d031276c97bd56e8a872395",
    },
    "blue_metal_plate": {
        "diff": "a906d0e554596fb76c6969f2f644c5e6",
        "nor_gl": "f14c0f01832f8b18c39f07e4b5d6f749",
    },
}
RESAMPLE = Image.Resampling.LANCZOS


def obtain(cache, filename, url, checksum):
    target = cache / filename
    if not target.exists() or hashlib.md5(target.read_bytes()).hexdigest() != checksum:
        temp = target.with_suffix(".part")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--max-time", "60", url, "-o", str(temp)], check=True)
        if hashlib.md5(temp.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Scan did not match the expected digest for {filename}")
        temp.replace(target)
    return target


def get_scan(cache, asset, channel):
    filename = f"{asset}_{channel}_1k.jpg"
    url = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/1k/{asset}/{filename}"
    target = obtain(cache, filename, url, SCANS[asset][channel])
    with Image.open(target) as im:
        return im.convert("RGB")


def save(name, data, quality):
    pixels = np.uint8(np.clip(data, 0, 255))
    Image.fromarray(pixels).save(OUT / name, quality=quality, optimize=True, subsampling=0)


def noise(rng, cols, rows, width, height):
    samples = rng.integers(0, 256, (rows, cols), dtype=np.uint8)
    surface = Image.fromarray(samples).resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(surface, dtype=np.float32) / 255


def normals(rgb, strength):
    vectors = rgb / 127.5 - 1
    vectors[:, :, :2] *= strength
    vectors /= np.maximum(.001, np.linalg.norm(vectors, axis=-1, keepdims=True))
    return (vectors + 1) * 127.5


def slate(cache):
    size = 1536
    rng = np.random.default_rng(874)
    # Sample an unbroken surface roughly twice across and three times down
    # the 18 m by 17 m court. Each map gets the same ratios and tile rotation.
    tile_w, tile_h = 675, 560
    def atlas(channel):
        scan = get_scan(cache, "pavement_01", channel).resize((tile_w, tile_h), RESAMPLE)
        pixels = np.asarray(scan, dtype=np.float32)
        atlas = np.empty((tile_h*3, tile_w*3, 3), dtype=np.float32)
        for row in range(3):
            for col in range(3):
                tile = pixels
                if (row+2*col)%3 == 1:
                    tile = tile[::-1, ::-1].copy()
                    if channel == "nor_gl":
                        tile[:, :, :2] = 255 - tile[:, :, :2]
                atlas[row*tile_h:(row+1)*tile_h, col*tile_w:(col+1)*tile_w] = tile
        return atlas[:size, :size]

    source = atlas("diff")
    packed = atlas("arm") / 255
    normal = atlas("nor_gl")
    v, u = np.mgrid[:size, :size].astype(np.float32) / size
    x, z = u*18-9, v*17-9
    luminance = source @ np.array([.2126,.7152,.0722], dtype=np.float32)
    neutral = np.array([92, 98, 111], dtype=np.float32)
    grain = np.maximum(luminance / np.median(luminance), .03) ** 1.37
    pigment = .60*(source-luminance[:, :, None])
    color = neutral * grain[:, :, None] + pigment

    # Individual slabs come from different quarry beds. Offsetting the colour
    # along their real joints preserves the photographed chips and corners.
    tile_x = np.floor(u*size/tile_w*10).astype(int)
    tile_z = np.floor(v*size/tile_h*10).astype(int)
    palette = np.array([[.90,.94,1.06],[.82,.87,.96],[1.07,.98,.92],
                        [.93,.95,.93],[1.04,1.04,1.02],[.91,.87,.84]])
    tint = palette[rng.integers(len(palette),size=(31,24))[tile_z,tile_x]]
    color *= tint
    # Runoff spreads from the nursery beds across the recessed joints. Only
    # isolated polished flags and damp patches pick up a sharper reflection.
    damp = np.clip((noise(rng, 12, 17, size, size)-.46)*3.1, 0, 1)
    damp *= np.clip((np.abs(x)-1.3)*.47, .06, 1) * (.55+.45*noise(rng,45,40,size,size))
    color *= (1-.15*damp)[:, :, None]
    occlusion = packed[:, :, 0] ** 1.7
    color *= (.64+.36*occlusion)[:, :, None]
    # Soft daylight through the upper vault. The arcade projects a rolling
    # edge to the pool of light; individual iron ribs remain visible within it.
    cloud = noise(rng, 6, 7, size, size)
    strip = x*.82+z*.46
    lit = np.exp(-((strip+1.55+.40*np.sin(z*.65))/2.35)**4)
    lit += .40*np.exp(-((strip-3.6)/1.28)**4)
    bars = np.abs(((z-x*.26+.11*np.sin(x*.6))/2.30+.5)%1-.5)
    shadow = .34+.66*np.clip((bars-.032)*10.0,0,1)
    fine_bars = np.abs(((x+z*.42)/1.12+.5)%1-.5)
    shadow *= .80+.20*np.clip((fine_bars-.027)*15,0,1)
    beam = np.clip(lit, 0, 1)*shadow*(.65+.35*cloud)
    color *= (1+beam[:, :, None]*np.array([.43,.32,.15]))
    # A fan of daylight spills out from the back gate, while the left sash
    # reflects the warmer wall across a small group of flags.
    gate_axis = x + .20*(z+8)
    gate = np.exp(-(gate_axis/(.78+.065*np.maximum(z+8,0)))**4)
    gate *= np.clip((-1.4-z)/5.6,0,1)*(.70+.30*shadow)
    warm = np.exp(-((x+3.75+.31*(z-1.4))/1.12)**2 - ((z-1.4)/3.40)**2)
    warm *= (.46+.54*cloud)*(.56+.44*shadow)
    color += gate[:,:,None]*np.array([70,68,53])+warm[:,:,None]*np.array([84,62,32])

    # Irregular low spots catch the dome, broken into individual skylights
    # by the reflected ironwork. Smaller pits and mortar channels flood first.
    bank = noise(rng,23,29,size,size)-.5
    ripple = noise(rng,111,119,size,size)-.5
    pit = (1-packed[:,:,0])*.28
    runoff = np.zeros_like(x)
    for cx,cz,w,h,tilt in [(2.66,2.70,1.22,.76,-.36),(3.28,.70,.59,.78,.34),
                           (1.65,4.05,.69,.38,-.28),(-1.28,-3.60,.69,.59,.15),
                           (3.02,-3.75,.47,.73,-.65),(-3.30,1.22,.78,.76,.21),
                           (-5.20,5.02,.68,.30,.27),(-.38,-6.60,.46,.44,.24)]:
        depth = 1-((x-cx+tilt*(z-cz))/w)**2-((z-cz)/h)**2
        runoff = np.maximum(runoff, np.clip((depth+1.25*bank+.24*ripple+pit)*2.8,0,1))
    wet = runoff * (.77+.23*noise(rng,54,62,size,size))
    color *= (1-.34*wet)[:,:,None]
    pane_u = np.abs(((x+.36*z)/.93+.098*bank+.014*ripple+.5)%1-.5)
    pane_v = np.abs(((z-.30*x)/1.45+.12*bank+.5)%1-.5)
    roof = np.clip((pane_u-.033)*21,0,1)*np.clip((pane_v-.026)*16,0,1)
    sky = .48+.52*cloud
    cold = np.clip((x+1.0)/3.2,0,1)
    cobalt = np.array([35,62,101])
    amber = np.array([106,75,49])
    glass_color = cold[:,:,None]*cobalt + (1-cold[:,:,None])*amber
    color += (wet*sky*(.11+.89*roof))[:,:,None]*glass_color

    # Ambient contact is stationary: planters and keeper stay in these
    # positions throughout the exhibit. The walking visitor is shadowed live.
    contact = np.ones_like(x)
    for side in [-1, 1]:
        for px,pz,half_w,half_d in [(5.27,-6.05,.81,1.30),(4.60,3.0,.68,1.26)]:
            dx = np.maximum(np.abs(x-side*px)-half_w,0)
            dz = np.maximum(np.abs(z-pz)-half_d,0)
            contact *= 1-.51*np.exp(-((dx/.23)**2+(dz/.29)**2))
    contact *= 1-.55*np.exp(-((x-.25)/.80)**2-((z+1.85)/.58)**2)
    contact *= 1-.26*np.exp(-((z+8.46)/.36)**2)
    color *= contact[:, :, None]
    save("slate.jpg", color, 87)
    # Level puddles suppress chipped face normals and show the much smoother
    # water surface in the moving camera's physical specular reflection.
    level = np.array([127.5,127.5,255])
    flooded = normal*(1-.89*wet[:,:,None])+level*(.89*wet[:,:,None])
    save("slate-normal.jpg", normals(flooded,.84), 85)
    dry_roughness = np.clip(.43+.45*packed[:, :, 1]-.28*damp, .31, .91)
    roughness = dry_roughness*(1-wet)+(.11+.077*cloud)*wet
    orm = np.stack((np.clip(occlusion, .48, 1), roughness, np.zeros_like(x)), axis=-1)
    # Light and luster are low-frequency; the compact map samples at half resolution.
    orm_img = Image.fromarray(np.uint8(orm*255)).resize((size//2,size//2),RESAMPLE)
    save("slate-orm.jpg", np.asarray(orm_img), 81)


def iron(cache):
    # Use the continuous unjointed centre of the pressed panel. Keep the
    # enamel close to white so the 3D model supplies the brass/iron paint hue.
    crop = (320,80,760,865)
    dim = (384,384)
    photo = get_scan(cache,"blue_metal_plate","diff").crop(crop).resize(dim,RESAMPLE)
    raw = np.asarray(photo,dtype=np.float32)
    luminance = raw @ np.array([.2126,.7152,.0722], dtype=np.float32)
    wear = np.clip((luminance-np.median(luminance))/40, -1, 1)
    dust = np.clip((raw[:,:,0]/np.maximum(1,raw[:,:,2])-.60)*2.2,0,1)
    tint = 236+23*wear
    enamel = np.stack((tint+4*dust,tint-5*dust,tint-13*dust), axis=-1)
    save("iron-wear.jpg",enamel,87)
    relief = get_scan(cache,"blue_metal_plate","nor_gl").crop(crop).resize(dim,RESAMPLE)
    save("iron-normal.jpg", normals(np.asarray(relief,dtype=np.float32),.57), 89)


def greenhouse(cache):
    filename = "abandoned_greenhouse_2k.hdr"
    url = "https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/2k/" + filename
    source = obtain(cache, filename, url, "4aced5ed1134298efd06d04a721c87c3")
    with source.open("rb") as stream:
        while stream.readline().strip():
            pass
        ay, h, ax, w = stream.readline().split()
        if (ay, ax) != (b"-Y", b"+X"):
            raise ValueError("Expected a north-up panorama")
        w,h = int(w),int(h)
        pixels = np.empty((h,w,4),dtype=np.uint8)
        for row in pixels:
            if stream.read(4) != bytes([2,2,w>>8,w&255]):
                raise ValueError("Invalid RGBE scanline")
            for channel in range(4):
                col = 0
                while col < w:
                    count = stream.read(1)[0]
                    if count > 128:
                        count -= 128
                        row[col:col+count,channel] = stream.read(1)[0]
                    else:
                        row[col:col+count,channel] = np.frombuffer(stream.read(count),np.uint8)
                    col += count
    sky = np.ldexp(pixels[:,:,:3].astype(np.float32), pixels[:,:,3,None].astype(int)-136)
    # Preserve the roof lattice in specular reflections. A green lower bounce
    # represents the planted aisles around the machine.
    probe = sky.reshape(128,h//128,256,w//256,3).mean(axis=(1,3))
    probe = np.minimum(probe,12) * (.49/np.median(probe))
    probe[:64] *= np.array([1.04,1.0,.94])
    probe[64:] *= np.array([.59,.68,.60])
    _, exponent = np.frexp(probe.max(axis=2))
    rgb = np.uint8(np.clip(probe*np.ldexp(256.,-exponent[:,:,None]),0,255))
    packed = np.dstack((rgb,np.uint8(exponent+128)))
    with (OUT/"glasshouse.hdr").open("wb") as f:
        f.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 128 +X 256\n")
        for row in packed:
            f.write(struct.pack("4B",2,2,1,0))
            for channel in row.T:
                for start in range(0,256,64):
                    f.write(bytes([64])+channel[start:start+64].tobytes())
    return sky


def rolled_glass(sky):
    rng = np.random.default_rng(72)
    w, h = 320, 512
    v, u = np.mgrid[:h,:w].astype(np.float32)
    aperture = np.exp(-((u-94)/197)**2-((v-105)/173)**2)
    coarse = noise(rng,7,19,w,h)
    ripples = noise(rng,56,9,w,h) + noise(rng,24,4,w,h)
    base = np.array([50,76,75]) + aperture[:,:,None]*[146,134,98]
    base += ((coarse-.5)*17+(ripples-1)*7)[:,:,None]
    # The low-frequency colour is transmitted skylight; distorted photographed
    # glazing bars and leaves appear on the darker, more reflective panes.
    sy = ((.24+v/h*.264)*sky.shape[0]+2.3*(coarse-.5)).astype(int)
    sx = ((.328+u/w*.108)*sky.shape[1]+3.8*(ripples-1)).astype(int)
    incident = sky[sy,sx]*.64
    reflectance = (incident*(2.51*incident+.03))/(incident*(2.43*incident+.59)+.14)
    reflection = 255*np.clip(reflectance,0,1)**.455*np.array([.83,.90,.86])
    base = base*.53 + reflection*.47
    pane = Image.fromarray(np.uint8(np.clip(base,0,255)))
    trees = Image.new("L",(w,h))
    brush = ImageDraw.Draw(trees)
    def limb(x,y,length,angle,level):
        end_x, end_y = x+length*cos(angle), y+length*sin(angle)
        brush.line((x,y,end_x,end_y), fill=96, width=level+1)
        if level>1:
            limb(end_x,end_y,length*.70,angle-.40,level-1)
            limb(end_x,end_y,length*.74,angle+.48,level-1)
        else:
            for _ in range(9):
                a,b = rng.normal(end_x,12),rng.normal(end_y,9)
                brush.ellipse((a,b,a+8,b+6), fill=int(rng.integers(46,129)))
    limb(375,455,164,-2.18,5)
    limb(-18,367,130,-1.22,4)
    pane.paste((51,71,60),(0,0,w,h),trees.filter(ImageFilter.GaussianBlur(3.2)))
    save("rolled-glass.jpg",np.asarray(pane),88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"flint"/"fern-materials")
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    slate(cache)
    iron(cache)
    rolled_glass(greenhouse(cache))
