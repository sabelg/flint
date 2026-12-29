"""Offline GIS reconciliation. All coordinates are east/south metres from the club."""
import math

import numpy as np
import rasterio as rio
import shapely as sh
from rasterio.features import shapes
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label
from shapely.geometry import Point, shape


# Spatial assignment of the city's tee polygons, from the rear toward the green.
# A shared pad does not imply a specific set of markers on the day of play.
PADS = [
    (29,28,27,26), (2,1,3,4), (13,12,11), (10,9,8), (60,61,62,63),
    (77,81,82,83,84), (117,118,119), (124,125,126), (69,67,68,66),
    (143,141,142), (130,131,134,135), (106,105,108,107), (139,138,137,136),
    (99,98,97,96), (95,94,93,92), (76,75,74), (51,52,53,54), (5,6,7)
]


def route_data(layer):
    surfaces = {p['city_id']:(p['type'], g) for p,g in layer('surfaces')}
    used = set()
    holes, markers = [], []
    for p,line in sorted(layer('holes'),key=lambda r:r[0]['hole']):
        index = p['hole'] - 1
        assert index == len(holes)
        a,b,c,d = (line.coords[k] for k in (0,1,-2,-1))
        assert any(t=='green' and g.covers(Point(d)) for t,g in surfaces.values())
        pads = PADS[index]
        assert sum(surfaces[k][1].covers(Point(a)) for k in pads)==1
        holes.append([*a,*b,*c,*d,p['par'],p['black_yd']])
        for rank,key in enumerate(pads):
            kind,g = surfaces[key]
            assert kind=='tee' and key not in used
            used.add(key)
            # Keep the jump and its nearest pair of markers on the municipal route.
            x,z = a if g.covers(Point(a)) else g.representative_point().coords[0]
            bearing = math.atan2(b[0]-x,z-b[1])
            if index==10: bearing -= .206
            # The markers must fit on the actual pad, including the very narrow ones.
            for width in np.arange(2.35,.54,-.10):
                if all(g.covers(Point(x+s*width*math.cos(bearing),z+s*width*math.sin(bearing))) for s in (-1,1)):
                    break
            else: raise ValueError(f'No room on tee {key}')
            markers.append([x,z,bearing,width,round(3*rank/(len(pads)-1))])
    assert len(holes)==18 and len(markers)==66
    assert used|{34,35}=={k for k,(t,g) in surfaces.items() if t=='tee'}
    return holes,markers


# Each seed is inside a pale region visually checked on the 2024 orthophoto.
# This excludes roads, roofs, bare grass, the baseball infield and old sand sites.
SAND = [
    (130,-361),(154,-365),(161,-353),(174,-263),(479,-234),(463,-220),
    (-60,-146),(241,-140),(157,-132),(161,-94),(53,-28),(288,-21),(335,-10),
    (578,65),(279,89),(658,94),(290,100),(301,108),(597,177),(384,225),
    (313,248),(312,267),(596,268),(370,340),(709,347),(813,346),(449,382),
    (765,429),(641,432),(441,487),(776,522),(586,556),(643,588),(633,617)
]


def sand_edges(data,ax,ay,foot):
    # Fit only small windows. Recover narrow necks while excluding detached pixels.
    regions=[]
    with rio.open(data/'aerial_2024.tif') as ort:
        for x,z in SAND:
            col,row=(~ort.transform)*(ax+x/foot,ay-z/foot)
            win=rio.windows.Window(int(col)-95,int(row)-95,191,191)
            r,g,b=ort.read(window=win).astype('int16')
            pale=(r>173)&(g>153)&(r>g+2)&(r>b+20)&(g>b+12)&(r-b<70)&(b>114)
            ids,_=label(binary_opening(binary_closing(pale,iterations=2),iterations=2))
            near=ids[78:113,78:113]
            k=np.bincount(near.ravel())[1:].argmax()+1
            mask=(gaussian_filter((ids==k).astype('f'),1.6)>.43).astype('uint8')
            affine=rio.Affine.scale(foot,-foot)*rio.Affine.translation(-ax,-ay)*ort.window_transform(win)
            outline=max((shape(poly) for poly,v in shapes(mask,mask=mask,transform=affine) if v),key=lambda s:s.area)
            outline=sh.Polygon(outline.exterior).buffer(.42).buffer(-.42).simplify(.20)
            assert 12<outline.area<480 and outline.distance(Point(x,z))<5,(x,z,outline.area)
            assert all(outline.intersection(other).area<.5 for other in regions)
            regions.append(outline)
    return regions
