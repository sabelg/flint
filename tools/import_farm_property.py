#!/usr/bin/env python3
"""Compile a local metric survey, north-up DEM and aerial image for the farm sketch."""
import argparse
import json
import math
import re
import struct
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw


def cross(a, b, c):
    return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])


def roof_triangles(polygon):
    """Triangulate an unclosed simple footprint, including concave corners."""
    ring = list(polygon)
    if sum(a[0]*b[1]-a[1]*b[0] for a, b in zip(ring, ring[1:]+ring[:1])) < 0:
        ring.reverse()
    while len(ring) > 2:
        for i, b in enumerate(ring):
            a, c = ring[i-1], ring[(i+1) % len(ring)]
            if cross(a,b,c) <= 0:
                continue
            if any(min(cross(a,b,p),cross(b,c,p),cross(c,a,p)) >= 0
                   for p in ring if p not in (a,b,c)):
                continue
            yield a,b,c
            ring.pop(i)
            break
        else:
            raise ValueError("Building footprints must be simple rings with distinct corners")


def compile_property(config, out):
    spec = json.loads(config.read_text())
    root = config.parent
    meta = {key: spec[key] for key in ("id","title","location","origin","start","sources","boundaryNote")}
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", meta["id"]):
        raise ValueError("The property needs a stable lowercase ID")
    x0,z0 = spec["gridOrigin"]
    step = float(spec["step"])
    dem = Image.open(root/spec["dem"])
    n = dem.width
    if dem.height != n or not 3 <= n <= 257 or not math.isfinite(step) or step <= 0:
        raise ValueError("Expected a square DEM of 3–257 vertex samples and a positive metric step")
    span = (n-1)*step
    # Sample x increases westwards in Flint, while image columns increase eastwards.
    elevation = [float(dem.getpixel((n-1-i,j))) for j in range(n) for i in range(n)]
    if not all(math.isfinite(h) and h != spec.get("nodata") for h in elevation):
        raise ValueError("Fill or trim the DEM's missing samples before import")
    base = math.floor(min(elevation))
    cm = [round((h-base)*100) for h in elevation]
    if max(cm) > 65535:
        raise ValueError("Vertical range exceeds one property tile")
    (out/"heights.bin").write_bytes(struct.pack("<"+"H"*len(cm),*cm))
    def sample(x,z):
        gx, gz = (x-x0)/step, (z-z0)/step
        if not (0 <= gx <= n-1 and 0 <= gz <= n-1):
            raise ValueError(f"Object or start point outside terrain at {x}, {z}")
        i,j = min(int(gx),n-2),min(int(gz),n-2)
        u,v = gx-i,gz-j
        a,b,c,d = [cm[j*n+i+k]/100 for k in (0,1,n,n+1)]
        return a*(1-u-v)+b*u+c*v if u+v<=1 else d*(u+v-1)+b*(1-v)+c*(1-u)
    sample(*meta["start"])
    aerial = Image.open(root/spec["aerial"]).convert("RGB")
    if aerial.width != aerial.height:
        raise ValueError("Expected a square, north-up aerial covering the DEM vertex extents")
    aerial.resize((256,256),Image.Resampling.LANCZOS).save(out/"locator.jpg",quality=90)
    ground = aerial.copy()
    def pixel(x,z):
        return ((x0+span-x)/span*(ground.width-1),(z-z0)/span*(ground.height-1))
    objects,ids,geometry = [],set(),bytearray()
    for rec in spec.get("objects",[]):
        key=rec["id"]
        if key in ids or not isinstance(key,str) or not key or not rec["source"]:
            raise ValueError("Each object needs a unique authored ID and provenance")
        ids.add(key)
        obj = {k:rec[k] for k in ("id","name","source")}
        if rec["kind"]=="building":
            ring = rec["footprint"]
            if len(ring)<3 or ring[0]==ring[-1] or len({tuple(p) for p in ring}) != len(ring):
                raise ValueError("Use an unclosed ring of at least three distinct vertices")
            x,z = [round(sum(p[k] for p in ring)/len(ring),2) for k in (0,1)]
            y = sample(x,z)
            height=float(rec["height"])
            if height <= 0 or not math.isfinite(height):
                raise ValueError("Building height must be positive and finite")
            bottom=min(sample(*p)-y for p in ring)-.15
            def point(p,h):
                return (round((p[0]-x)*100),round(h*100),round((p[1]-z)*100))
            payload=bytearray()
            def tri(a,b,c,color):
                for p in (a,b,c):
                    payload.extend(struct.pack("<hhhBBB",*p,*color))
            for a,b,c in roof_triangles(ring):
                tri(point(c,height),point(b,height),point(a,height),(128,121,105))
            for a,b in zip(ring,ring[1:]+ring[:1]):
                lo,hi=point(a,bottom),point(a,height)
                end,top=point(b,bottom),point(b,height)
                tri(lo,end,top,(188,175,149))
                tri(lo,top,hi,(188,175,149))
            # Use a ring of surrounding pixels to fill the baked roof for move/hide edits.
            mask=Image.new("1",ground.size)
            ImageDraw.Draw(mask).polygon([pixel(*p) for p in ring],fill=1)
            points=[pixel(*p) for p in ring]
            cx,cy=pixel(x,z)
            swatches=[ground.getpixel((min(ground.width-1,max(0,round(px+math.copysign(4,px-cx)))),
                                       min(ground.height-1,max(0,round(py+math.copysign(4,py-cy)))))) for px,py in points]
            fill=tuple(sorted(ch[k] for ch in swatches)[len(swatches)//2] for k in range(3))
            ground.paste(fill,mask=mask)
            kind=1
            obj["footprint"]=ring
        elif rec["kind"]=="tree":
            x,z=rec["position"]
            y=sample(x,z)
            if rec["radius"]<=0: raise ValueError("Tree radius must be positive")
            kind=3
            payload=struct.pack("<HB",round(rec["radius"]*100),rec["seed"])
        elif rec["kind"]=="bed":
            x,z=rec["position"]
            y=sample(x,z)
            dx,dz=rec["halfVector"]
            sample(x+dx,z+dz)
            sample(x-dx,z-dz)
            if math.hypot(dx,dz)<.1: raise ValueError("Bed endpoints must differ")
            kind=2
            payload=struct.pack("<hhB",round(dx*100),round(dz*100),rec["crop"])
        else:
            raise ValueError("Unsupported object kind: "+rec["kind"])
        anchor=[round(v*100) for v in (x,z,y)]
        if any(abs(v)>32767 for v in anchor) or len(payload)>65535:
            raise ValueError("Object exceeds the centimetre geometry record range: "+key)
        obj.update(kind=kind,x=anchor[0]/100,z=anchor[1]/100,y=anchor[2]/100,meshIndex=len(objects))
        geometry.extend(struct.pack("<BhhhH",kind,*anchor,len(payload))+payload)
        objects.append(obj)
    (out/"objects.bin").write_bytes(geometry)
    ground.save(out/"ground.jpg",quality=92)
    detail=ground.resize((2*n-1,2*n-1),Image.Resampling.BILINEAR)
    (out/"ground-colors.bin").write_bytes(detail.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes())
    meta.update(objects=objects,grid=dict(side=n,step=step,westAxisMin=x0,southAxisMin=z0),
                datum="Metres; local X west and Z south",verticalOffset=base,
                parcel=spec.get("parcel",[]),soils=spec.get("soils",[]))
    (out/"survey.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("survey",type=Path)
    parser.add_argument("output",type=Path,help="new property directory")
    args=parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            staged=Path(tmp)/"property"
            staged.mkdir()
            compile_property(args.survey,staged)
            staged.rename(args.output)
    except (ValueError,KeyError,TypeError,OSError,OverflowError,struct.error,IndexError) as exc:
        parser.exit(1,f"Property import failed: {exc}\n")
    print("Created",args.output)

if __name__=="__main__":
    main()
