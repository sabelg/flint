"""Rebake Crown of Salt's surface maps with Python, NumPy, Pillow and curl.

The game ships with ready-to-use bakes. The first bake downloads the pinned CC0
photographs and tangent-space maps into the chosen --cache directory.
"""
import argparse
import hashlib
import struct
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

OUT = Path(__file__).resolve().parent
BASE = "https://dl.polyhaven.org/file/ph-assets"
PHOTOS = {
    "weathered_planks": ("5d7c9e7088bfa54490ba03ba15b660d8", "119541f6b143f21f0a6e9774e9208905"),
    "plastered_wall_02": ("3ca0d02e87ad5c6eb21efa4b05b7748e", "5419137dd937f95a849b884258fb8bb5"),
    "white_sandstone_bricks_03": ("66a5b590dd1a7786219ac3de31958577", "630b80240908aeda36ba1a6f269bd284"),
    "ceramic_roof_01": ("5c8b9deb160ae011b496f7d0b8470cbb", "c4648f1aedde8db601990f46d8bcde4d"),
    "mud_cracked_dry_03": ("6a86cfde5a73073397fcd13a5b6fed94", "fb1e722403440bb1790f35970645930c"),
}
SKY = "belfast_sunset_puresky_2k.hdr"
SIZE = 768
SOFT = Image.Resampling.LANCZOS


def obtain(cache, name, url, checksum):
    target = cache / name
    def matches(path):
        return path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == checksum
    if not matches(target):
        part = target.with_suffix(".part")
        subprocess.run(["curl", "-fsSL", "--retry", "2", "--max-time", "90", url, "-o", str(part)], check=True)
        if not matches(part):
            raise ValueError(f"Source checksum mismatch for {name}")
        part.replace(target)
    return target


def surface(cache, name, normal=False, size=SIZE, repeat_x=1, repeat_y=1):
    channel = "nor_gl" if normal else "diff"
    file = f"{name}_{channel}_1k.jpg"
    src = obtain(cache, file, f"{BASE}/Textures/jpg/1k/{name}/{file}", PHOTOS[name][int(normal)])
    with Image.open(src) as im:
        tile = im.convert("RGB").resize((size // repeat_x, size // repeat_y), SOFT)
        pixels = np.tile(np.asarray(tile, dtype=np.float32), (repeat_y, repeat_x, 1))
        if pixels.shape[:2] != (size, size):
            pixels = np.asarray(Image.fromarray(pixels.astype('uint8')).resize((size,size), SOFT),dtype=np.float32)
    return pixels


def jpeg(name, array, quality=88):
    Image.fromarray(np.clip(array, 0, 255).astype("uint8")).save(OUT / name, quality=quality, optimize=True, subsampling=0)


def toned(rgb, median, power=1):
    reference = np.maximum(np.median(rgb[::4, ::4], axis=(0,1)), 1)
    return np.clip((rgb / reference)**power * np.array(median), 0, 248)


def relief(normals, weight):
    vectors = normals / 127.5 - 1
    vectors[:, :, :2] *= weight
    vectors /= np.maximum(.001, np.linalg.norm(vectors, axis=2, keepdims=True))
    return (vectors + 1) * 127.5


def mask_mix(base, addition, coverage):
    a = np.clip(coverage, 0, 1)[:, :, None]
    return base * (1 - a) + addition * a


def facade(cache, variant):
    """The arched openings have stone voussoirs, recessed glass and timber shutters."""
    y, x = (np.mgrid[:SIZE, :SIZE] + .5) / SIZE
    mortar = surface(cache, "white_sandstone_bricks_03", repeat_x=2, repeat_y=2)
    wall = surface(cache, "plastered_wall_02")
    masonry = toned(mortar, [194,172,144] if variant else [210,191,161], .67)
    plaster = toned(wall,[202,172,141] if variant else [230,214,185], .88)
    exposure = (.40 if variant else .18) + .55*np.clip((y-.79)*4.2,0,1)
    rgb = mask_mix(plaster, masonry, exposure)
    normals = mask_mix(surface(cache, "plastered_wall_02", True),
                       surface(cache, "white_sandstone_bricks_03", True, repeat_x=2, repeat_y=2), exposure)
    nflat = np.array([128,128,255])
    stone = toned(wall,[206,185,156],.54)
    wood = toned(surface(cache,"weathered_planks",repeat_x=2),[82,65,52],.72)
    height = np.zeros(x.shape, dtype=np.float32)
    # The upper cornice has a cast shadow, repeating dentils and a stone coping.
    shade = (1 - .21*np.exp(-((y-.095)/.034)**2)) * (1-.15*np.exp(-((y-.955)/.055)**2))
    rgb *= shade[:,:,None]
    for ya, yb, tint in [(.020,.030,.76),(.032,.052,1.11),(.055,.070,.67),(.078,.090,.91),(.924,.936,.68),(.940,.967,.93)]:
        band=(y>=ya)&(y<=yb)
        rgb[band]=np.clip(stone[band]*tint,0,255)
        height[band]=1.8
    dentils=(y>.069)&(y<.082)&((x*48)%1<.55)
    rgb[dentils]=stone[dentils]*.83
    for j, center in enumerate([.19,.50,.81]):
        dx=x-center
        spring=.344 if not variant else .380
        radius=.071
        base=.730
        arch_dist=np.sqrt(dx*dx+((y-spring)*.87)**2)
        # Above the spring the opening is elliptical; below it the jambs run plumb.
        distance=np.where(y<spring,arch_dist,np.abs(dx))-radius
        arch=(y<spring)&(distance>=0)&(distance<.017)
        jamb=(y>=spring)&(y<base+.010)&(distance>=0)&(distance<.015)
        reveal=(y<base)&(distance<.003)
        rgb[reveal]*=.29
        normals[reveal]=nflat
        height[reveal]=-3.1
        rgb[jamb]=stone[jamb]*.91
        height[jamb]=2.2
        wedges=np.floor((np.arctan2((spring-y)*.87,dx)+np.pi)*13/np.pi)
        joints=((np.arctan2((spring-y)*.87,dx)+np.pi)*13/np.pi)%1
        voussoir=.94+.046*np.sin(wedges*7+j)-.25*np.exp(-((joints-.5)/.055)**2)
        rgb[arch]=stone[arch]*voussoir[arch,None]
        height[arch]=2.8
        interior=(y<base-.011)&(distance<-.004)
        # Uneven panes reflect open sky in the upper sash and warm rooms below.
        pane=np.clip((base-y)/(base-spring),0,1)
        glint=.78+.20*np.sin(dx*62-y*15+j)+.10*np.sin(y*43)
        if (j+variant)%3==0:
            glass=np.stack([101-50*pane,72-14*pane,47+25*pane],axis=-1)
        else:
            glass=np.stack([44+18*pane,45+26*pane,46+38*pane],axis=-1)
        rgb[interior]=glass[interior]*glint[interior,None]
        frame=(np.abs(dx)<.0035)|(np.abs(y-.485)<.004)
        if variant:
            frame|=(np.abs(dx-.032)<.002)|(np.abs(dx+.032)<.002)
        tracery=(y<spring)&(np.abs(np.sin(np.arctan2((spring-y)*.87,dx)*5))<.075)
        bars=interior&(frame|tracery)
        rgb[bars]=wood[bars]*.68
        height[bars]=-.7
        for low,high,scale in [(base+.009,base+.026,.65),(base-.005,base+.009,1.1)]:
            sill=(np.abs(dx)<.097)&(y>low)&(y<high)
            rgb[sill]=stone[sill]*scale
            height[sill]=2.9
        if (j+variant)%3!=1:
            for side in [-1,1]:
                offset=dx*side
                shutter=(offset>.089)&(offset<.119)&(y>spring+.023)&(y<base-.014)
                weather=np.mean(wood,axis=2)/74
                board=np.where(((y-spring)*65)%1<.23,.58,1.0)
                pigment=np.array([91,107,99]) if variant else np.array([109,86,69])
                rgb[shutter]=(weather*board)[shutter,None]*pigment
                height[shutter]=1.25
    # Combine cut stone relief with the photographed micro surface.
    gy,gx=np.gradient(height)
    normals[:,:,0]-=55*gx
    normals[:,:,1]+=55*gy
    return rgb, relief(normals,.77)


def town(cache):
    left, ln = facade(cache,0)
    right,rn = facade(cache,1)
    roof=toned(surface(cache,"ceramic_roof_01",repeat_x=2),[201,177,152],.84)
    # Preserve the value of each fired tile but subdue bright green lichen.
    neutral=np.mean(roof/np.array([201,177,152]),axis=2)
    roof=.53*roof+.47*neutral[:,:,None]*np.array([201,177,152])
    roof_normal=relief(surface(cache,"ceramic_roof_01",True,repeat_x=2),.98)
    timber=toned(surface(cache,"weathered_planks"),[183,169,148],.84)
    timber_normal=relief(surface(cache,"weathered_planks",True),.79)
    jpeg("craft.jpg",np.vstack([np.hstack([left,right]),np.hstack([roof,timber])]),91)
    jpeg("craft-normal.jpg",np.vstack([np.hstack([ln,rn]),np.hstack([roof_normal,timber_normal])]),88)
    # Raw color is carried by the mesh. These maps give it a pale, neutral grain.
    color=surface(cache,"weathered_planks",size=512)
    plaster=surface(cache,"plastered_wall_02",size=512)
    gray=.62*np.mean(toned(color,[216]*3,.65),axis=2)+.38*np.mean(toned(plaster,[224]*3,.7),axis=2)
    jpeg("detail.jpg",np.repeat(gray[:,:,None],3,axis=2))
    dn=.65*surface(cache,"weathered_planks",True,512)+.35*surface(cache,"plastered_wall_02",True,512)
    jpeg("detail-normal.jpg",relief(dn,.64))


def salt_pan(cache):
    size=1024
    y,x=np.mgrid[:size,:size]/size
    cracks=surface(cache,"mud_cracked_dry_03",size=size,repeat_x=3,repeat_y=3)
    mud=toned(cracks,[163,154,151],.72)
    # Periodically warped Voronoi ridges describe the evaporite polygons at a
    # larger scale. Photogrammetric dry mud provides the smaller crystal breaks.
    px=x+.008*np.sin(y*8*np.pi)+.004*np.sin((x+y)*12*np.pi)
    py=y+.009*np.cos(6*np.pi*x)
    first=np.full_like(x,2.)
    second=first.copy()
    rng=np.random.default_rng(4108)
    for gy in range(9):
        for gx in range(9):
            sx=(gx+.1+.8*rng.random())/9
            sy=(gy+.1+.8*rng.random())/9
            dx=(px-sx+.5)%1-.5
            dy=(py-sy+.5)%1-.5
            d=np.sqrt(dx*dx+dy*dy)
            second,first=np.minimum(second,np.maximum(first,d)),np.minimum(first,d)
    grain=np.clip(np.mean(cracks,axis=2)/np.mean(cracks),.47,1.52)
    seam=np.exp(-((second-first)/(.0032+.0022*grain))**2)
    efflorescence=.24+.22*(1+np.sin(2*np.pi*(x+y)+np.sin(8*np.pi*y)))*grain
    salt=mask_mix(mud,toned(cracks,[215,211,199],.51),efflorescence)
    salt+=seam[:,:,None]*[36,35,33]
    jpeg("salt.jpg",salt,88)
    normal=surface(cache,"mud_cracked_dry_03",True,size=size,repeat_x=3,repeat_y=3)
    dy,dx=np.gradient(seam)
    normal[:,:,0]-=115*dx
    normal[:,:,1]+=115*dy
    jpeg("salt-normal.jpg",relief(normal,.86),85)


def read_hdr(path):
    with path.open("rb") as stream:
        while stream.readline().strip():
            pass
        orientation,h,azimuth,w=stream.readline().split()
        if (orientation,azimuth)!=(b"-Y",b"+X"):
            raise ValueError("Expected a north-up equirectangular HDRI")
        w,h=int(w),int(h)
        rgbe=np.empty((h,w,4),dtype=np.uint8)
        for y in range(h):
            if stream.read(4)!=bytes((2,2,w>>8,w&255)):
                raise ValueError("Expected Radiance RLE scanline")
            for c in range(4):
                col=0
                while col<w:
                    control=stream.read(1)[0]
                    if control>128:
                        count=control-128
                        rgbe[y,col:col+count,c]=stream.read(1)[0]
                    else:
                        count=control
                        rgbe[y,col:col+count,c]=np.frombuffer(stream.read(count),dtype=np.uint8)
                    col+=count
        return np.ldexp(rgbe[:,:,:3].astype(np.float32),rgbe[:,:,3,None].astype(int)-136)


def write_probe(linear):
    _,exp=np.frexp(linear.max(axis=2))
    rgbe=np.empty((*linear.shape[:2],4),dtype="uint8")
    rgbe[:,:,:3]=np.clip(linear*np.ldexp(256.,-exp)[:,:,None],0,255).astype("uint8")
    rgbe[:,:,3]=exp+128
    with (OUT/"evening.hdr").open("wb") as stream:
        stream.write(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 128 +X 256\n")
        for row in rgbe:
            stream.write(struct.pack("4B",2,2,1,0))
            for channel in row.T:
                for start in range(0,256,64):
                    stream.write(bytes([64])+channel[start:start+64].tobytes())


def evening(cache):
    path=obtain(cache,SKY,f"{BASE}/HDRIs/hdr/2k/{SKY}","4bb56d6163ef1c7ec762e4a7ef8ede81")
    hdr=read_hdr(path)
    h,w=hdr.shape[:2]
    sky=hdr[:h//2].copy()
    # Match the scene key at +102 degrees. Dome longitude zero points along
    # +X; Flint measures light azimuth clockwise from +Z.
    solar=np.argmax(np.mean(sky[-int(h*.09):],axis=(0,2)))
    shift=int(w*((90-102)%360)/360)-solar
    sky=np.roll(sky,shift,axis=1)
    median=max(float(np.median(sky)),.0001)
    linear=sky*(.23/median)
    # Protect cloud structure around the sun and keep the northern sky blue.
    filmic=(linear*(2.51*linear+.03))/(linear*(2.43*linear+.59)+.14)
    display=np.clip(filmic,0,1)**(1/2.2)
    horizon=display[-2:-1]
    # Dome extends ~2.6 degrees below level. Continue the horizon into this
    # margin so the lower hemisphere's capture tripod and ground never appear.
    margin=int(round(h*.0145))
    jpeg("vesper.jpg",255*np.concatenate([display,np.repeat(horizon,margin,axis=0)]),91)
    # Keep a compact latitude-longitude HDR probe for lighting. The
    # lower hemisphere represents the bounce from the pale salt basin.
    # HdrImage.sample_equirect maps +X to u=.5, while the dome maps +X to u=0.
    sky_light=np.roll(hdr,shift+w//2,axis=1).copy()*(.36/median)
    sky_light[h//2:]=np.array([.30,.30,.32])
    small=sky_light.reshape(128,h//128,256,w//256,3).mean((1,3))
    write_probe(small)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=Path.home()/".cache"/"flint"/"saltcrown-scans")
    cache=parser.parse_args().cache
    cache.mkdir(parents=True,exist_ok=True)
    town(cache)
    salt_pan(cache)
    evening(cache)


if __name__=="__main__":
    main()
