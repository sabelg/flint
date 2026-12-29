"""Resample USGS 3DEP 1/3 arc-second bare earth elevations for the Aspen site.
Offline dataset preparation only. Build and runtime use the local numeric samples.
Example: python elevation.py /path/to/USGS_13_n40w107.tif
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image

LAT, LON = 39.187572, -106.817302
N, M = 1024, 192
Image.MAX_IMAGE_PIXELS = 120000000
with Image.open(sys.argv[1]) as tile:
    dx, dy, _ = tile.tag_v2[33550]
    _, _, _, west, north, _ = tile.tag_v2[33922]
    assert tile.size == (10812, 10812) and tile.mode == 'F'
    # Cooper is the north face of the model. +X runs west.
    lat = np.deg2rad(LAT)
    W = np.sqrt(1-0.00669438*np.sin(lat)**2)
    mx = np.pi/180 * 6378137*np.cos(lat)/W
    mz = np.pi/180 * 6378137*(1-0.00669438)/W**3
    angle = np.arange(N)*(np.pi*2/N)
    t = np.arange(M+1)[:,None]/M
    radius = 76 + 1650*t + 12774*t**3
    x = ((LON-west) - radius*np.sin(angle)/mx)/dx - .5
    y = ((north-LAT) + radius*np.cos(angle)/mz)/dy - .5
    assert x.min()>0 and y.min()>0 and x.max()<tile.width-1 and y.max()<tile.height-1
    a,b=int(x.min()),int(y.min())
    h = np.asarray(tile.crop((a,b,int(x.max())+2,int(y.max())+2)))
    assert np.min(h)>1500 and np.max(h)<4600
    def heights(u,v):
        u,v=np.asarray(u)-a,np.asarray(v)-b
        i,j=u.astype(int),v.astype(int)
        top=h[j,i]*(1-u+i)+h[j,i+1]*(u-i)
        bottom=h[j+1,i]*(1-u+i)+h[j+1,i+1]*(u-i)
        return top*(1-v+j)+bottom*(v-j)
    datum=heights((LON-west)/dx-.5,(north-LAT)/dy-.5)
    # Join the surrounding streets at grade. Retain measured heights beyond 190 m.
    q=np.clip((radius-76)/114,0,1)
    field=(heights(x,y)-datum)*(q*q*(3-2*q))-2*(1-q)
    assert field.min()>-512 and field.max()<2048
    print(f'Site {datum:.2f}m, relief {field.min():.2f} to {field.max():.2f}m, {field.size} samples')
    np.rint((field+512)*16).astype('<u2').tofile(Path(__file__).with_name('elevations.dem'))
